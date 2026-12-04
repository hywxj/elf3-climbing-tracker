import torch

from elf3_climbing.contact_traversal import FINISH_REWARD, UP_WEIGHTS, GroundRelease, TraversalProgress


def inputs():
    n = torch.zeros(1)
    double = torch.full((1, 2), 185.)
    return dict(target_feet=double, source_feet=double * 0., target_aux=torch.zeros(1, 4),
                source_aux=n, leg_inside=n + 1., foot_region=n.bool() | True,
                inward=n + .3, near_edge=n + .8, root_above_target=n + .80, speed=n,
                angular_speed=n, vz=n, upright=n + 1., sole_up=double * 0. + 1.,
                nonfoot=n, unsafe=n.bool(), slip=n, action_rate=n, rise=.6)


def test_up_requires_continuous_bilateral_support_and_pays_once():
    task = TraversalProgress(torch.tensor([370.]), .02)
    state = inputs()
    for _ in range(24):
        _, complete = task.step(**state)
        assert not complete.item()
    terms, complete = task.step(**state)
    assert complete.item()
    assert terms["finish"].item() == FINISH_REWARD
    terms, complete = task.step(**state)
    assert not complete.item()
    assert terms["finish"].item() == 0


def test_kneeling_and_contact_impulses_cannot_buy_completion_or_repeat_progress():
    task = TraversalProgress(torch.tensor([370.]), .02)
    state = inputs()
    state["target_feet"] = torch.zeros(1, 2)
    state["target_aux"][:, 3] = 370.
    totals = torch.zeros(6)
    for _ in range(60):
        terms, complete = task.step(**state)
        totals += torch.tensor([terms[k].item() for k in ("forward", "lift", "legs", "load", "feet", "stand")])
        assert not complete.item()
    assert torch.all(totals <= torch.tensor(UP_WEIGHTS) + 1e-6)
    assert torch.equal(totals[-2:], torch.zeros(2))
    state["target_feet"].fill_(500.)
    state["unsafe"].fill_(True)
    terms, complete = task.step(**state)
    assert terms["safety"].item() < 0
    assert all(terms[k].item() == 0 for k in ("load", "feet", "stand", "finish"))


def test_down_requires_measured_platform_departure_and_recovers_on_target_ground():
    task = TraversalProgress(torch.tensor([370.]), .02, down=True)
    state = inputs()
    for _ in range(30):
        terms, complete = task.step(**state)
        assert not complete.item()
        assert terms["feet"].item() == 0
    state["source_feet"].fill_(185.)
    state["target_feet"].zero_()
    task.step(**state)
    state["source_feet"].zero_()
    state["target_feet"].fill_(185.)
    for _ in range(24):
        _, complete = task.step(**state)
        assert not complete.item()
    _, complete = task.step(**state)
    assert complete.item()


def test_strict_finish_rejects_overload_and_needs_one_second_after_recovery():
    task = TraversalProgress(torch.tensor([370.]), .02, strict=True, scale=.5)
    state = inputs()
    state["pelvis_ready"] = torch.ones(1, dtype=torch.bool)
    state["unsafe_drive"] = torch.ones(1, dtype=torch.bool)
    for _ in range(60):
        _, complete = task.step(**state)
        assert not complete.item()
    state["unsafe_drive"].zero_()
    for _ in range(49):
        _, complete = task.step(**state)
        assert not complete.item()
    terms, complete = task.step(**state)
    assert complete.item()
    assert terms["finish"].item() == FINISH_REWARD


def test_single_release_requires_continuous_same_leg_and_other_ground_support():
    release = GroundRelease(torch.tensor([380., 380.]), .02)
    height = torch.tensor([[.05, 0.], [0., .05]])
    ground = torch.tensor([[0., 100.], [100., 0.]])
    deck = torch.zeros_like(ground)
    valid = torch.ones(2, dtype=torch.bool)
    assert not release.step(height, ground, deck, valid).any()
    assert not release.step(height.flip(1), ground.flip(1), deck, valid).any()
    assert not release.step(height, ground, deck, valid).any()
    assert not release.step(height, ground, deck, valid).any()
    assert release.step(height, ground, deck, valid).all()
    assert not release.step(height, ground, deck, valid).any()
    release.reset(torch.arange(2))
    for _ in range(5):
        assert not release.step(torch.full_like(height, .05), deck, deck, valid).any()
    assert not release.observed.any()


def test_single_release_can_require_net_inward_progress():
    release = GroundRelease(torch.tensor([380.]), .02, min_forward=.03)
    foot = torch.tensor([[.05, 0.]])
    ground = torch.tensor([[0., 100.]])
    deck = torch.zeros_like(ground)
    valid = torch.ones(1, dtype=torch.bool)
    for x in (-.20, -.18, -.19, -.19):
        assert not release.step(foot, ground, deck, valid, torch.tensor([x])).item()
    assert release.step(foot, ground, deck, valid, torch.tensor([-.165])).item()
