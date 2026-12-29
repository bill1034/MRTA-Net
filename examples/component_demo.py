import torch

from mrta.training.bayesian_displacement import exchange, select_pairs
from mrta.training.entropic_ot import EntropicOT
from mrta.training.losses import soft_loss
from mrta.training.markov_patch_bank import MarkovPatchBank, observations, patch_mean


def main():
    torch.manual_seed(17)
    weak = torch.rand(1, 3, 352, 352)
    strong = weak.square()
    foreground = torch.full_like(weak[:, :1], 0.99)
    foreground[:, :, :88, :88] = 0.95
    prob = torch.cat((1 - foreground, foreground), dim=1)
    uncertainty = torch.where(foreground == 0.95, 1.0, 0.01)
    other = prob.clone()
    other[:, 0, :88, :88] = 0.999
    other[:, 1, :88, :88] = 0.001
    scores = observations(prob, other, other, prob, uncertainty, uncertainty)
    keys = [("demo", "image0:channel0", q) for q in range(16)]
    bank = MarkovPatchBank()
    for step in range(1, 5):
        for key, values in zip(keys, scores[0]):
            bank.observe(key, values)
        bank.commit(step, successful=True)
    post = bank.posterior(keys, "cpu").unsqueeze(0)
    reliability = post[..., 2:].sum(-1)
    print("Patch reliability", reliability.reshape(4, 4))

    patches = patch_mean(prob)
    agreement = scores[..., 2] > 0.9
    quality = torch.ones_like(reliability)
    args = (post, post, patches, patches, agreement, quality, quality)
    to_weak = select_pairs(*args, mode="R")
    to_strong = select_pairs(*args, mode="R")
    assert to_weak and to_strong
    assert select_pairs(*args, mode="I")
    weights = 1 - uncertainty
    mixed = exchange(weak, strong, prob, prob, weights, weights, to_weak, to_strong)
    assert torch.equal(mixed[0][:, :, :88, :88], strong[:, :, :88, 88:176])
    assert (mixed[2][:, 1, :88, :88] == 0.99).all()
    assert (mixed[4][:, :, :88, :88] > 0).all()
    print("Receiving and source patches", to_weak, to_strong)

    transport = EntropicOT()
    selected = transport.selection(prob, prob, uncertainty, uncertainty)
    decoder = torch.randn(1, 128, 44, 44, requires_grad=True)
    encoder = torch.randn_like(decoder, requires_grad=True)
    cost = transport(decoder, encoder, selected)
    cost.backward()
    for feature in (decoder, encoder):
        assert torch.isfinite(feature.grad).all() and feature.grad.abs().sum() > 0
    student = torch.randn_like(prob).softmax(dim=1)
    weight = reliability.view(1, 1, 4, 4).repeat_interleave(88, 2).repeat_interleave(88, 3)
    teaching = soft_loss(student, prob.detach(), weight * (1 - uncertainty))
    assert torch.isfinite(teaching)
    for param in transport.parameters():
        assert torch.isfinite(param.grad).all() and param.grad.abs().sum() > 0
    print("Teaching loss", teaching.item(), "Transport cost", cost.item())


if __name__ == "__main__":
    main()
