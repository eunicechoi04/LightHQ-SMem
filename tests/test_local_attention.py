import unittest

import torch
import torch.nn.functional as F

import hqsmem  # noqa: F401  (puts DMAOT-VOTS2023/dmaot on sys.path)
from networks.layers.attention import (
    LocalGatedPropagation,
    MultiheadLocalAttentionV3,
)


def dense_reference(module, q, k, v):
    n, c, height, width = q.shape
    if module.use_linear:
        q = module.linear_Q(q)
        k = module.linear_K(k)
        v = module.linear_V(v)
    window_area = module.window_size * module.window_size
    hidden_dim = c // module.num_head
    relative_emb = module.relative_emb_k(q).view(
        n, module.num_head, window_area, height * width
    )
    padded_local_mask, _ = module.compute_mask(height, width, device=q.device)
    qk_mask = (~padded_local_mask).float()
    q = (q / module.T).view(n, module.num_head, hidden_dim, height * width)
    k = k.view(n, module.num_head, hidden_dim, height * width)
    v = v.view(n, module.num_head, hidden_dim, height * width)
    qk = q.transpose(-1, -2) @ k
    pad_pixel = module.max_dis * module.dilation
    padded_qk = F.pad(
        qk.view(n, module.num_head, height * width, height, width),
        (pad_pixel, pad_pixel, pad_pixel, pad_pixel),
        value=-1e8,
    )
    padded_qk = padded_qk - qk_mask * 1e8
    valid = padded_local_mask.expand(n, module.num_head, -1, -1, -1)
    padded_qk[valid] += relative_emb.transpose(-1, -2).reshape(-1)
    padded_qk = module.dropout(padded_qk)
    local_qk = padded_qk[valid]
    global_qk = padded_qk[:, :, :, module.max_dis:-module.max_dis,
                          module.max_dis:-module.max_dis].reshape(
                              n, module.num_head, height * width, height * width
                          )
    local_attn = torch.softmax(
        local_qk.reshape(n, module.num_head, height * width, window_area),
        dim=3,
    )
    global_attn = torch.softmax(global_qk, dim=3)
    agg_bias = torch.einsum(
        "bhnw,hcw->nbhc", local_attn, module.relative_emb_v
    ).reshape(height * width, n, c)
    agg_value = (global_attn @ v.transpose(-2, -1)).permute(2, 0, 1, 3)
    agg_value = agg_value.reshape(height * width, n, c)
    output = module.projection(agg_value + agg_bias)
    return output, local_attn


def unfold_reference(module, q, k, v, u):
    """The prototype's LocalGatedPropagation.forward (zero-padded unfold of K
    and V + einsum), kept as the reference for the dense-GEMM rewrite."""
    n, c, h, w = v.size()
    hidden_dim = module.hidden_dim
    if module.use_linear:
        q = k = module.linear_QK(q)
        v = torch.sigmoid(module.linear_V(v)) * module.linear_V(v)
        u = torch.sigmoid(module.linear_U(u)) * module.linear_U(u)
        if module.num_head > 1:
            v = v.view(-1, 2, module.num_head, hidden_dim // 2,
                       h * w).permute(0, 2, 1, 3, 4).reshape(n, -1, h, w)
            u = u.view(-1, 2, module.num_head, hidden_dim // 2,
                       h * w).permute(4, 0, 2, 1, 3).reshape(h * w, n, -1)
        else:
            u = u.permute(2, 3, 0, 1).reshape(h * w, n, -1)
    area = module.window_size * module.window_size
    qk_mask = 1 - module.pad_and_unfold(torch.ones(1, 1, h, w)).view(1, 1, area, h * w)
    relative_emb = module.relative_emb_k(q).view(n, module.num_head, area, h * w)
    q = (q / module.T).view(-1, module.d_att, h, w)
    k = k.view(-1, module.d_att, h, w)
    v = v.view(-1, module.num_head, hidden_dim, h * w)
    unfolded_k = module.pad_and_unfold(k).view(n * module.num_head, module.d_att, area, h, w)
    qk = (q.unsqueeze(2) * unfolded_k).sum(dim=1).view(n, module.num_head, area, h * w)
    if module.use_dis:
        qk = 2 * qk - module.pad_and_unfold(k.pow(2).sum(dim=1, keepdim=True)).view(
            n, module.num_head, area, h * w)
    qk = qk + relative_emb
    qk = qk - qk_mask * 1e+8
    local_attn = torch.softmax(qk, dim=2)
    unfolded_v = module.pad_and_unfold(v.view(n, -1, h, w)).view(
        n, module.num_head, hidden_dim, area, h * w)
    agg_value = torch.einsum("bhwn,bhdwn->nbhd", local_attn, unfolded_v).reshape(h * w, n, -1)
    output = module.projection(module.dw_conv(agg_value * u, (h, w)))
    return output, local_attn


class LocalAttentionTests(unittest.TestCase):
    def test_dense_local_gated_propagation_matches_unfold_reference(self):
        cases = [
            # (num_head, max_dis, dilation, use_linear, use_dis, batch, h, w)
            (1, 7, 1, False, False, 1, 9, 13),   # DeAOT's configuration
            (1, 2, 1, False, False, 1, 3, 4),    # window larger than the frame
            (2, 2, 2, True, False, 2, 6, 7),
            (2, 1, 1, False, True, 1, 5, 5),
        ]
        for num_head, max_dis, dilation, use_linear, use_dis, batch, h, w in cases:
            with self.subTest(heads=num_head, max_dis=max_dis, dilation=dilation,
                              use_linear=use_linear, use_dis=use_dis):
                torch.manual_seed(3)
                d_qk, d_vu, d_att = 8, 8, 4
                module = LocalGatedPropagation(
                    d_qk=d_qk, d_vu=d_vu, num_head=num_head, max_dis=max_dis,
                    dilation=dilation, use_linear=use_linear, enable_corr=False,
                    d_att=d_att if not use_linear else None, use_dis=use_dis,
                    expand_ratio=2).eval()
                q = torch.randn(batch, d_qk if use_linear else d_att * num_head, h, w)
                k = torch.randn_like(q)
                v = torch.randn(batch, d_vu if use_linear else module.expand_d_vu, h, w)
                u = torch.randn(batch, d_vu, h, w) if use_linear else \
                    torch.randn(h * w, batch, module.expand_d_vu)
                with torch.no_grad():
                    expected_output, expected_attn = unfold_reference(module, q, k, v, u)
                    output, attn = module(q, k, v, u, (h, w))
                torch.testing.assert_close(attn, expected_attn, rtol=1e-5, atol=1e-6)
                torch.testing.assert_close(output, expected_output, rtol=1e-5, atol=1e-5)

    def test_local_window_aggregation_matches_dense_reference(self):
        torch.manual_seed(7)
        module = MultiheadLocalAttentionV3(
            d_model=8,
            num_head=2,
            dropout=0.0,
            max_dis=1,
        ).eval()
        q = torch.randn(1, 8, 3, 4)
        k = torch.randn_like(q)
        v = torch.randn_like(q)

        expected_output, expected_attention = dense_reference(module, q, k, v)
        actual_output, actual_attention = module(q, k, v)

        torch.testing.assert_close(actual_output, expected_output, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(actual_attention, expected_attention, rtol=1e-5, atol=1e-6)

    def test_local_gated_values_match_dense_reference(self):
        torch.manual_seed(11)
        height, width = 3, 4
        token_count = height * width
        module = LocalGatedPropagation(
            d_qk=4,
            d_vu=4,
            num_head=2,
            max_dis=1,
            dilation=1,
            use_linear=False,
            enable_corr=False,
            d_att=2,
            expand_ratio=2,
        ).eval()
        q = torch.randn(1, 4, height, width)
        k = torch.randn_like(q)
        v = torch.randn(1, 8, height, width)
        u = torch.randn(token_count, 1, 8)

        actual_output, local_attention = module(q, k, v, u, (height, width))
        global_attention = torch.zeros(1, 2, token_count, token_count)
        query_grid = torch.arange(token_count).reshape(height, width)
        window_index = 0
        for offset_y in range(-1, 2):
            for offset_x in range(-1, 2):
                for y in range(height):
                    for x in range(width):
                        key_y = y + offset_y
                        key_x = x + offset_x
                        if 0 <= key_y < height and 0 <= key_x < width:
                            query_index = query_grid[y, x]
                            key_index = query_grid[key_y, key_x]
                            global_attention[:, :, query_index, key_index] = (
                                local_attention[:, :, window_index, query_index]
                            )
                window_index += 1

        values = v.view(1, 2, 4, token_count)
        dense_aggregate = (
            global_attention @ values.transpose(-2, -1)
        ).permute(2, 0, 1, 3).reshape(token_count, 1, 8)
        expected_output = dense_aggregate * u
        expected_output = module.dw_conv(expected_output, (height, width))
        expected_output = module.projection(expected_output)
        torch.testing.assert_close(actual_output, expected_output, rtol=1e-5, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
