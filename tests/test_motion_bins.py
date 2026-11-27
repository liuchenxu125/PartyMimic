import torch

from partymimic.motion import MotionLib


def test_partial_bins_and_per_clip_foot_floors():
    # Two clips share a length and are nonadjacent in the library.
    lengths = [53, 50, 53, 2]
    lib = MotionLib.__new__(MotionLib)
    lib.device = "cpu"
    lib._set_lengths(lengths)
    lib._init_bins()
    assert lib.bin_start.tolist() == [0, 50, 53, 103, 153, 156]
    assert lib.bin_clip.tolist() == [0, 0, 1, 2, 2, 3]
    expected_bins = torch.searchsorted(lib.bin_start, torch.arange(lib.num_frames), right=True) - 1
    torch.testing.assert_close(lib.frame_bin, expected_bins)

    generator = torch.Generator().manual_seed(7)
    lib.lazy_fk = False
    lib.body_p = torch.rand(lib.num_frames, 2, 3, generator=generator)
    lib.body_v = torch.rand(lib.num_frames, 2, 3, generator=generator)
    lib.body_R = lib.body_w = torch.empty(lib.num_frames, 0)
    lib.set_ref_contact([0, 1], q=0.35, margin=0.03, vmax=0.8)
    expected = []
    for pos, vel in zip(lib.body_p.split(lengths), lib.body_v.split(lengths), strict=True):
        z = pos[..., 2]
        expected.append((z < torch.quantile(z, 0.35, dim=0) + 0.03) & (vel[..., :2].norm(dim=-1) < 0.8))
    torch.testing.assert_close(lib.ref_contact, torch.cat(expected).float(), rtol=0, atol=0)


def test_bin_features_and_clustering_follow_the_per_bin_statistics():
    lib = MotionLib.__new__(MotionLib)
    lib.device = "cpu"
    lib._set_lengths([99, 51, 2])
    lib._init_bins()
    rng = torch.Generator().manual_seed(19)
    lib.root_p = torch.randn(lib.num_frames, 3, generator=rng)
    lib.root_v = torch.randn(lib.num_frames, 3, generator=rng)
    lib.root_w = torch.randn(lib.num_frames, 3, generator=rng)
    lib._qd = torch.randn(lib.num_frames, 27, generator=rng)
    expected = []
    for b in range(lib.num_bins):
        f = lib.frame_bin == b
        z = lib.root_p[f, 2]
        expected.append(torch.stack((z.mean(), z.std(unbiased=False), lib.root_v[f, :2].norm(dim=-1).mean().log1p(),
                                     lib.root_w[f, 2].abs().mean(), lib.qd[f].norm(dim=-1).mean().log1p())))
    features = torch.stack(expected)
    torch.testing.assert_close(lib.bin_features(), features)

    x = (features - features.mean(0)) / features.std(0).clamp(min=1e-6)
    centers = x[torch.randperm(len(x), generator=torch.Generator().manual_seed(5))[:2]]
    for _ in range(4):
        labels = torch.cdist(x, centers).argmin(1)
        centers = torch.stack([x[labels == i].mean(0) for i in range(2)])
    torch.testing.assert_close(lib.bin_clusters(2, iters=4, seed=5), torch.cdist(x, centers).argmin(1))
