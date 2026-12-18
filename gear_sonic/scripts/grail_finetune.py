"""Run Isaac-GR00T N1.7 fine-tuning with the same Lab100 RGB transform as the training loop."""

import runpy

import numpy as np

from gear_sonic.utils.grail.randomization import enabled
from gear_sonic.utils.mujoco_sim.gemini336l import RGB_SHAPE


class TrainingRGB:
    """N1.7 apply_with_replay protocol. One draw per sample, fresh pixel noise per frame."""

    rng = None

    def __call__(self, *, image):
        if self.rng is None:
            # PyTorch seeds NumPy independently in each manual training worker.
            self.rng = np.random.default_rng(np.random.randint(2**32))
        rng = self.rng
        params = (
            rng.uniform(.7, 1.4) if rng.random() < .5 else 1.,
            rng.uniform(.7, 1.3) if rng.random() < .5 else 1.,
            rng.uniform(-.045, .045) if rng.random() < .65 else 0.,
            rng.uniform(.65, 1.45) if rng.random() < .5 else 1.,
            rng.uniform(0, .05) if rng.random() < .25 else 0.,
            (int(rng.choice([3, 5])), rng.uniform(.1, 1.5)) if rng.random() < .25 else None,
        )
        return self.replay(image=image, saved_augmentations=params)

    def replay(self, *, image, saved_augmentations):
        import cv2

        if image.shape != RGB_SHAPE or image.dtype != np.uint8:
            raise ValueError(f"Expected full-frame Gemini RGB, got {image.shape} {image.dtype}")
        brightness, contrast, hue, saturation, sigma, blur = saved_augmentations
        if brightness != 1 or contrast != 1:
            mean = cv2.mean(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY))[0] if contrast != 1 else 0.
            image = cv2.addWeighted(image, brightness * contrast, image, 0., brightness * mean * (1 - contrast))
        if hue or saturation != 1:
            hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV_FULL)
            levels = np.arange(256)
            table = np.column_stack(((levels + round(256 * hue)) % 256,
                                     np.minimum(255, levels * saturation), levels)).astype(np.uint8)
            image = cv2.cvtColor(cv2.LUT(hsv, table[None]), cv2.COLOR_HSV2RGB_FULL)
        if sigma:
            noise = self.rng.standard_normal(image.shape, dtype=np.float32)
            image = cv2.add(image, noise * (255 * sigma), dtype=cv2.CV_8U)
        if blur:
            size, std = blur
            image = cv2.GaussianBlur(image, (size, size), std)
        return dict(image=image, replay=saved_augmentations)


def launch():
    from gr00t.experiment import experiment

    class LabTrainer(experiment.Gr00tTrainer):
        def get_train_dataloader(self):
            processor = self.train_dataset.processor
            if (not processor.use_albumentations or processor.letter_box_transform
                    or (processor.shortest_image_edge, processor.crop_fraction) != (RGB_SHAPE[0], 1.)):
                raise ValueError("Lab100 requires N1.7 full-frame preprocessing (320, 1.0)")
            # Replace any checkpoint ColorJitter. Evaluation and checkpoint loading stay upstream.
            processor.train_image_transform = TrainingRGB() if enabled() else processor.eval_image_transform
            return super().get_train_dataloader()

    experiment.Gr00tTrainer = LabTrainer
    runpy.run_module("gr00t.experiment.launch_finetune", run_name="__main__")


if __name__ == "__main__":
    launch()
