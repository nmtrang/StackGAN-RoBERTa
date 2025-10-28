import torch
import unittest
from unittest.mock import MagicMock, patch
from src.engine import train_new_fn
import tempfile
import shutil

class TestEngine(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.temp_dir)

    @patch('src.engine.calculate_fid_and_is')
    @patch('src.util.save_img_results')
    def test_train_new_fn_accumulates_images(self, mock_save_img_results, mock_calculate_fid_and_is):
        # Mocking the dataloader to produce a fixed number of batches
        dataloader = [(torch.randn(2, 768), torch.randn(2, 3, 64, 64)) for _ in range(3)]

        # Mocking args
        args = MagicMock()
        args.device = 'cpu'
        args.TRAIN_MAX_EPOCH = 1
        args.TRAIN_COEFF_KL = 1.0
        args.image_save_dir = self.temp_dir

        # Mocking models and optimizers
        netG = MagicMock()
        netD = MagicMock()
        optimizerG = MagicMock()
        optimizerD = MagicMock()

        # Setting up return values for mocked functions
        def side_effect(text_emb, images):
            return torch.sigmoid(torch.randn(text_emb.shape[0])).requires_grad_()
        netG.return_value = (None, torch.randn(2, 3, 64, 64), torch.randn(2, 128), torch.randn(2, 128))
        netD.side_effect = side_effect
        mock_calculate_fid_and_is.return_value = (0.5, 0.5)

        # Calling the function
        train_new_fn(
            dataloader,
            args,
            netG,
            netD,
            torch.ones(2),
            torch.zeros(2),
            torch.randn(2, 100),
            torch.randn(2, 100),
            optimizerD,
            optimizerG,
            1,
            0
        )

        # Verifying that calculate_fid_and_is was called once with the correct number of images
        self.assertEqual(mock_calculate_fid_and_is.call_count, 1)
        # The total number of images should be batch_size * num_batches = 2 * 3 = 6
        self.assertEqual(mock_calculate_fid_and_is.call_args[0][0].shape[0], 6)
        self.assertEqual(mock_calculate_fid_and_is.call_args[0][1].shape[0], 6)

if __name__ == '__main__':
    unittest.main()
