import copy
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import torch
from torch import nn

from duet import data, distill, loss, models, train


class TinyBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(16, 5)
        self.views = []

    def forward(self, input_ids, pixel_values=None, **kwargs):
        self.views.append((pixel_values is not None, torch.is_grad_enabled()))
        hidden = self.embed(input_ids).cumsum(dim=1)
        if pixel_values is not None:
            hidden = hidden + pixel_values[:, None, :]
        return SimpleNamespace(last_hidden_state=hidden)


class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = TinyBackbone()
        self.lm_head = nn.Linear(5, 16, bias=False)


class DuetTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)

    def test_settings(self):
        for family, (student, teacher) in data.FAMILIES.items():
            for mode, image in (("single", student), ("dual", teacher)):
                args = train.parse_args(["--family", family, "--setting", mode, "--out", "run"])
                self.assertEqual(args.image_teacher, image)
                self.assertEqual(args.student, student)
                indices = [i for s in range(args.steps) for i in train.batch_indices(8000, args, s)]
                self.assertEqual(len(set(indices)), 4800)

    def test_train_config(self):
        cli = ["--family", "qwen3", "--setting", "dual", "--out", "runs/test"]
        args = train.parse_args(cli)
        self.assertEqual((args.rho, args.visual_weight, args.steps), (0.2, 0.5, 300))
        with TemporaryDirectory() as directory:
            path = Path(directory) / "train.json"
            path.write_text('{"rho": 0.1, "steps": 4}')
            args = train.parse_args(cli + ["--config", str(path), "--steps", "7"])
            self.assertEqual((args.rho, args.visual_weight, args.steps), (0.1, 0.5, 7))

    def test_routing_is_per_response(self):
        values = torch.tensor([9.0, 4.0, 3.0, 8.0, 5.0, 0.0, 0.2, 0.1, 0.0, 0.05])
        high, low = loss.route(values, [5, 5], 0.2, 0.5)
        self.assertEqual(high.nonzero().flatten().tolist(), [0, 6])
        for v in (high, low):
            torch.testing.assert_close(v.reshape(2, 5).sum(1), torch.full((2,), 0.25))
        self.assertEqual(float(high[0] / low[1]), 4.0)
        self.assertFalse((high * low).any())
        high, low = loss.route(values[:1], [1], 0.2, 0.5)
        self.assertEqual((high.item(), low.item()), (1.0, 0.0))

    def test_chunked_gradients(self):
        for setting in ("dual", "single"):
            student, vision, language = (nn.Linear(4, 13) for _ in range(3))
            reference = copy.deepcopy(student)
            hidden = torch.randn(17, 4, requires_grad=True)
            h = hidden.detach().clone().requires_grad_()
            image, text, contrast = (torch.randn_like(h) for _ in range(3))
            lengths = [5, 12]
            value, count = loss.backward(
                student,
                hidden * 1.0,
                vision,
                image,
                language,
                text,
                contrast,
                lengths,
                setting,
                0.2,
                0.5,
                3,
                0.7,
            )
            with torch.no_grad():
                head, states = (reference, h) if setting == "dual" else (vision, image)
                p, q = head(states).softmax(-1), head(contrast).softmax(-1)
                mid = (p + q) / 2
                js = ((p * (p.log() - mid.log()) + q * (q.log() - mid.log())) / 2).sum(-1)
                mask = torch.zeros_like(js, dtype=torch.bool)
                mask[:5][js[:5].topk(1).indices] = True
                mask[5:][js[5:].topk(2).indices] = True
                target = torch.where(mask[:, None], vision(image), language(text)).log_softmax(-1)
            logp = reference(h).log_softmax(-1)
            kl = (logp.exp() * (logp - target)).sum(-1)
            dense = (
                sum(
                    (vals[sel].mean() + vals[~sel].mean()) / 2
                    for vals, sel in zip(kl.split(lengths), mask.split(lengths))
                )
                * 0.7
                / len(lengths)
            )
            dense.backward()
            self.assertEqual(count, 3)
            self.assertAlmostEqual(value, dense.item(), places=6)
            torch.testing.assert_close(h.grad, hidden.grad)
            torch.testing.assert_close(reference.weight.grad, student.weight.grad)
            self.assertIsNone(vision.weight.grad)
            self.assertIsNone(language.weight.grad)

    def test_teacher_forcing_alignment(self):
        prompts = [
            {"ids": torch.tensor([1, 2]), "no_image": torch.tensor([3])},
            {"ids": torch.tensor([4]), "no_image": torch.tensor([5, 6, 7])},
        ]
        responses = [torch.tensor([8, 9]), torch.tensor([10])]
        for key in ("ids", "no_image"):
            batch, mask = distill.teacher_forcing(
                [dict(p, grid=None, pixel_values=torch.zeros(1, 5)) for p in prompts],
                responses,
                key,
                0,
                "cpu",
            )
            targets = batch["input_ids"][:, 1:][mask[:, :-1]]
            self.assertEqual(targets.tolist(), [8, 9, 10])
            self.assertEqual("pixel_values" in batch, key == "ids")

    def test_only_student_receives_gradients(self):
        for setting in ("single", "dual"):
            student, image, language = TinyModel(), TinyModel(), TinyModel()
            if setting == "single":
                image.load_state_dict(student.state_dict())
            examples = [
                {
                    "ids": torch.tensor([1, 3, 4]),
                    "no_image": torch.tensor([1, 4]),
                    "language": torch.tensor([2, 4]),
                    "grid": None,
                    "pixel_values": torch.randn(1, 5),
                }
                for _ in range(3)
            ]
            responses = [torch.randint(0, 16, (j + 3,)) for j in range(6)]
            options = SimpleNamespace(
                setting=setting,
                micro_batch=2,
                responses=2,
                rho=0.2,
                visual_weight=0.5,
                chunk_size=4,
            )
            metrics = distill.train_batch(
                options,
                student,
                image,
                language,
                models.frozen_head(image, 16, "cpu"),
                models.frozen_head(language, 16, "cpu"),
                examples,
                responses,
                0,
                "cpu",
            )
            self.assertGreater(metrics["loss"], 0)
            self.assertTrue(all(p.grad is not None for p in student.parameters()))
            self.assertTrue(all(p.grad is None for m in (image, language) for p in m.parameters()))
            self.assertEqual((False, False) in image.model.views, setting == "single")
            self.assertEqual((False, False) in student.model.views, setting == "dual")
            self.assertEqual(set(language.model.views), {(False, False)})
