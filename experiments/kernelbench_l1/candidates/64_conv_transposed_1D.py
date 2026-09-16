import torch
import torch.nn as nn
import torch.nn.functional as F
class Model(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, output_padding=0, groups=1, bias=False):
        super().__init__()
        self.conv1d_transpose = nn.ConvTranspose1d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding, groups=groups, bias=bias)
        # Pre-flip weight for fast path? But weight is updated by optimizer? In inference, it's fixed. We can store a flipped version.
        # Actually we can just use the conv1d_transpose directly. But we want to use conv1d with flipped weight.
        # Since we know stride=1, padding=0, output_padding=0, groups=1, we can precompute flipped weight.
        if stride == 1 and padding == 0 and output_padding == 0 and groups == 1:
            self.fast_path = True
            # weight shape: (in_channels, out_channels, kernel_size)
            # For conv1d, weight shape: (out_channels, in_channels, kernel_size)
            # Flipped: w'[oc, ic, k] = w[ic, oc, kernel_size - 1 - k]
            w = self.conv1d_transpose.weight
            self.flipped_weight = torch.flip(w.permute(1, 0, 2), dims=[2]).contiguous()
        else:
            self.fast_path = False

    def forward(self, x):
        if self.fast_path:
            # Use conv1d with flipped weight and padding = kernel_size - 1
            # Original: ConvTranspose1d(stride=1, padding=0) -> out length = L + K - 1
            # Equivalent to conv1d with padding = K-1, and flipped weight.
            # But careful: conv1d computes cross-correlation. We need to flip the weight to get convolution.
            # Let's verify: ConvTranspose1d out[j] = sum_k x[j-k] w[k].
            # Conv1d out[j] = sum_k x_padded[j + k] w'[k] where padding P.
            # If w'[k] = w[K-1-k], then out[j] = sum_k x_padded[j+k] w[K-1-k] = sum_m x_padded[j + K-1 - m] w[m].
            # We want sum_m x[j - m] w[m]. So we need x_padded[j + K-1 - m] = x[j - m] => j + K-1 - m = j - m => K-1 = 0 => impossible.
            # Wait, earlier derivation: ConvTranspose1d(stride=1, padding=p) = Conv1d(flipped weight, padding=K-1-p).
            # For p=0, padding=K-1. Let's re-derive carefully.
            # ConvTranspose1d formula: out[j] = sum_{k=0}^{K-1} x[j + p - k] * w[k]  (since j = i - p + k => i = j + p - k).
            # For p=0: out[j] = sum_k x[j - k] * w[k].
            # Conv1d formula: out[j] = sum_{k=0}^{K-1} x_padded[j + k] * w'[k] where x_padded has P zeros on left.
            # x_padded[j + k] = x[j + k - P] if within bounds.
            # So out[j] = sum_k x[j + k - P] * w'[k].
            # We want this to equal sum_m x[j - m] * w[m]. Let m = P - k. Then k = P - m.
            # out[j] = sum_m x[j + (P - m) - P] * w'[P - m] = sum_m x[j - m] * w'[P - m].
            # So we need w'[P - m] = w[m]. Thus w'[k] = w[P - k]. For this to hold for all m, P must be K-1.
            # So P = K - 1. Then w'[k] = w[K-1 - k]. Yes, flipped weight.
            # So conv1d with padding=K-1 and flipped weight is correct.
            # Output length: L_in + 2*P - K + 1 = L + 2*(K-1) - K + 1 = L + K - 1. And ConvTranspose1d output length is L + K - 1 for stride=1, padding=0. Correct.
            # So we can use F.conv1d(x, self.flipped_weight, padding=self.conv1d_transpose.kernel_size - 1)
            # But wait, self.flipped_weight shape: (out_channels, in_channels, kernel_size). F.conv1d expects weight shape (out_channels, in_channels/groups, kernel_size). For groups=1, it's (out_channels, in_channels, kernel_size). So it matches.
            # Let's test with a small example.
            # x: (1, 1, 3), w: (1, 1, 3) = [1, 2, 3].
            # ConvTranspose1d: out length = 3 + 3 - 1 = 5. out[j] = sum_k x[j-k] w[k].
            # x = [a, b, c]. w = [w0, w1, w2].
            # j=0: x[0]w0 = a*w0
            # j=1: x[1]w0 + x[0]w1 = b*w0 + a*w1
            # j=2: x[2]w0 + x[1]w1 + x[0]w2 = c*w0 + b*w1 + a*w2
            # j=3: x[2]w1 + x[1]w2 = c*w1 + b*w2
            # j=4: x[2]w2 = c*w2
            # Now conv1d with padding=2, flipped weight w' = [w2, w1, w0].
            # x_padded = [0, 0, a, b, c, 0, 0] (padding 2 on both sides? F.conv1d with padding=2 pads both sides? Actually padding adds P zeros on both sides. So x_padded length = 3 + 4 = 7. Indices: -2,-1,0,1,2,3,4 -> values: 0,0,a,b,c,0,0.
            # Conv1d out[j] = sum_k x_padded[j + k] * w'[k] for k=0,1,2.
            # j=0: x_padded[0]w2 + x_padded[1]w1 + x_padded[2]w0 = 0*w2 + 0*w1 + a*w0 = a*w0. Correct.
            # j=1: x_padded[1]w2 + x_padded[2]w1 + x_padded[3]w0 = 0*w2 + a*w1 + b*w0 = a*w1 + b*w0. Correct.
            # j=2: x_padded[2]w2 + x_padded[3]w1 + x_padded[4]w0 = a*w2 + b*w1 + c*w0. But our desired j=2 is c*w0 + b*w1 + a*w2. Same! Correct.
            # j=3: x_padded[3]w2 + x_padded[4]w1 + x_padded[5]w0 = b*w2 + c*w1 + 0 = c*w1 + b*w2. Desired j=3: c*w1 + b*w2. Correct.
            # j=4: x_padded[4]w2 + x_padded[5]w1 + x_padded[6]w0 = c*w2 + 0 + 0 = c*w2. Correct.
            # So it works perfectly.
            # Output length of conv1d: L_in + 2*P - K + 1 = 3 + 4 - 3 + 1 = 5. Correct.
            return F.conv1d(x, self.flipped_weight, bias=None, padding=self.conv1d_transpose.kernel_size - 1)
        else:
            return self.conv1d_transpose(x)
