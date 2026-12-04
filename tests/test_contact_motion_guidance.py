import torch

from elf3_climbing.contact_motion_guidance import MotionGuidance, MotionSample


def sample(**change):
    scalar = torch.zeros(1)
    pair = torch.zeros(1, 2)
    result = MotionSample(
        clearance=pair - .17, inward=pair - .35, landing_margin=pair - .10,
        landing_gap=pair + .10, foot_xy=torch.tensor([[[.10, .15], [.10, -.15]]]),
        foot_speed=pair, foot_load=pair, arm_load=scalar + 70, knee_load=scalar + 200,
        arm_slip=scalar, com_xy=pair, com_inward=scalar, pelvis_inward=scalar - .10,
        pelvis_height=scalar + .40, root_height=scalar + .60, upright=scalar + .8,
        root_speed=scalar, root_vz=scalar, source_load=scalar,
        unsafe=scalar.bool(), done=scalar.bool(),
        heading_error=scalar, lateral_error=scalar, torso_inward=scalar,
        torso_forward=scalar, com_forward=scalar, com_upward=scalar,
        foot_rel_forward=pair + .35, foot_rel_height=pair - .60,
        approach=scalar, recent_push=scalar.bool(), angular_speed=scalar, action_rate=scalar,
        braced=scalar.bool(), takeoff=scalar.bool(),
    )
    return result._replace(**change)


def test_takeoff_geometry_pays_only_new_progress_and_requires_clearance():
    guide = MotionGuidance(torch.tensor([380.]), .02, .60, recovery_weight=0.)
    terms, _ = guide.step(sample())
    assert all(t.item() == 0 for t in terms.values())
    terms, _ = guide.step(sample(inward=torch.full((1, 2), .15)))
    assert terms["place_left"].item() == terms["place_right"].item() == 0
    raised = sample(clearance=torch.full((1, 2), .05), inward=torch.full((1, 2), .15))
    terms, _ = guide.step(raised)
    assert terms["place_left"].item() > 0
    assert terms["lift_right"].item() > 0
    guide.step(sample())
    terms, _ = guide.step(raised)
    assert terms["place_left"].item() == terms["lift_right"].item() == 0


def test_lift_rewards_early_supported_progress_from_ground_height():
    guide = MotionGuidance(torch.tensor([380.]), .02, .60)
    initial = sample(clearance=torch.full((1, 2), -.58))
    terms, _ = guide.step(initial)
    assert terms["lift_left"].item() == 0

    partial_lift = initial._replace(clearance=torch.tensor([[-.50, -.58]]))
    terms, _ = guide.step(partial_lift)
    assert terms["lift_left"].item() > 0
    assert terms["lift_right"].item() == terms["place_left"].item() == 0

    guide.step(initial)
    terms, _ = guide.step(partial_lift)
    assert terms["lift_left"].item() == 0


def test_valid_foot_dwell_has_no_landing_order_and_locks_the_planted_foot():
    for side in (0, 1):
        guide = MotionGuidance(torch.tensor([380.]), .02, .60, recovery_weight=0.)
        guide.step(sample())
        forces = torch.zeros(1, 2)
        forces[:, side] = 145
        valid = sample(foot_load=forces, clearance=torch.zeros(1, 2),
                       inward=torch.full((1, 2), .14), landing_margin=torch.full((1, 2), .05))
        first, planted = guide.step(valid)
        assert first["first_foot"].item() == 0
        guide.step(sample())
        for _ in range(5):
            terms, planted = guide.step(valid)
        assert terms["first_foot"].item() == 3.
        assert planted[0, side] and not planted[0, 1-side]
        terms, _ = guide.step(valid._replace(foot_load=torch.zeros(1, 2), clearance=torch.full((1, 2), .08)))
        assert terms["lift_left" if side == 0 else "lift_right"].item() == 0


def test_safe_unloading_and_recovery_are_gated_by_real_support():
    guide = MotionGuidance(torch.tensor([380.]), .02, .60)
    guide.step(sample())
    terms, _ = guide.step(sample(arm_load=torch.zeros(1), knee_load=torch.zeros(1)))
    assert terms["safe_unload"].item() == terms["pelvis_rise"].item() == 0
    both = sample(foot_load=torch.full((1, 2), 175.), landing_margin=torch.full((1, 2), .05),
                  com_xy=torch.tensor([[.10, 0.]]), clearance=torch.zeros(1, 2))
    transfer = 0.
    for _ in range(10):
        terms, planted = guide.step(both)
        transfer += terms["feet_transfer"].item()
    assert planted.all()
    assert transfer > 0
    ending, _ = guide.step(both._replace(done=torch.ones(1, dtype=torch.bool), unsafe=torch.ones(1, dtype=torch.bool)))
    assert ending["recovery_shape"].item() < 0
    assert ending["pelvis_rise"].item() == ending["place_left"].item() == 0


def test_uncontrolled_down_gives_no_lowering_reward():
    guide = MotionGuidance(torch.tensor([380.]), .02, .60, down=True)
    guide.step(sample(source_load=torch.tensor([380.])))
    terms, _ = guide.step(sample(root_height=torch.tensor([.75]), root_vz=torch.tensor([-1.2])))
    assert terms["controlled_lower"].item() == terms["lower_left"].item() == 0


def test_low_pose_seed_does_not_pay_existing_foot_support():
    guide = MotionGuidance(torch.tensor([380.]), .02, .60)
    stance = sample(foot_load=torch.full((1, 2), 170.), landing_margin=torch.full((1, 2), .06))
    for _ in range(5):
        terms, physical_stance = guide.step(stance)
        assert terms["first_foot"].item() == terms["second_foot"].item() == 0
    assert physical_stance.all()


def test_transfer_progress_and_recovery_ignore_repeated_hanging():
    guide = MotionGuidance(torch.tensor([380.]), .02, .60, stage="transfer")
    guide.step(sample())
    for _ in range(51):
        guide.step(sample())
    assert guide.tried_recovery.item()
    terms, _ = guide.step(sample(pelvis_inward=torch.tensor([.15]), com_inward=torch.tensor([.15]),
                                 foot_rel_forward=torch.full((1, 2), -.12)))
    assert guide.stall_time.item() == 0 and guide.recovered.item()
    assert guide.body_transferred.item() and terms["transfer_inward"].item() > 0
    assert terms["tuck_left"].item() > 0 and terms["pelvis_rise"].item() == 0
    for _ in range(126):
        terms, _ = guide.step(sample())
        if guide.failed.item():
            assert terms["stall_failure"].item() == -3.
            break
    assert guide.failed.item()
    terms, _ = guide.step(sample())
    assert terms["stall_failure"].item() == 0


def test_drive_requires_forward_and_upward_motion_after_a_measured_push():
    guide = MotionGuidance(torch.tensor([380.]), .02, .60)
    guide.step(sample())
    pushed = sample(recent_push=torch.tensor([True]), com_upward=torch.tensor([.3]))
    terms, _ = guide.step(pushed)
    assert terms["drive"].item() == 0
    terms, _ = guide.step(pushed._replace(com_forward=torch.tensor([.3]), torso_forward=torch.tensor([.3])))
    assert terms["drive"].item() > 0


def test_weighted_launch_gives_partial_feedback_and_pays_coordination_once():
    guide = MotionGuidance(torch.tensor([380.]), .02, .60, scale=.5,
                           stage="transfer", drive_reward="weighted")
    guide.step(sample())
    push = sample(recent_push=torch.tensor([True]), com_upward=torch.tensor([.30]))
    terms, _ = guide.step(push)
    assert terms["drive"].item() > 0 and terms["drive_bonus"].item() == 0
    coordinated = push._replace(com_forward=torch.tensor([.30]), torso_forward=torch.tensor([.25]))
    terms, _ = guide.step(coordinated)
    assert terms["drive_bonus"].item() == .5
    terms, _ = guide.step(coordinated)
    assert terms["drive_bonus"].item() == 0
    assert guide.launch_paid.item() <= 2.


def test_staged_foothold_requires_entry_unless_reconstructed_at_the_start():
    guide = MotionGuidance(torch.tensor([380.]), .02, .60, stage="transfer")
    deny = torch.tensor([False])
    guide.step(sample(), foothold_ready=deny)
    foot = sample(foot_load=torch.full((1, 2), 160.), landing_margin=torch.full((1, 2), .05))
    for _ in range(6):
        terms, planted = guide.step(foot, foothold_ready=deny)
    assert not planted.any() and terms["first_foot"].item() == 0.
    for _ in range(5):
        terms, planted = guide.step(foot, foothold_ready=~deny)
    assert planted.all() and terms["first_foot"].item() > 0.


def test_near_deck_keeps_lift_and_foothold_credit_while_withholding_edge_credit():
    guide = MotionGuidance(torch.tensor([380.]), .02, .60)
    near = torch.tensor([True])
    guide.step(sample(), withhold_crossing=near)
    above_edge = sample(clearance=torch.full((1, 2), .05), inward=torch.full((1, 2), .15),
                        landing_margin=torch.full((1, 2), .05))
    terms, _ = guide.step(above_edge, withhold_crossing=near)
    assert terms["lift_left"].item() > 0
    assert terms["place_left"].item() == 0.
    both = above_edge._replace(foot_load=torch.full((1, 2), 160.))
    for _ in range(5):
        terms, planted = guide.step(both, withhold_crossing=near)
    assert planted.all() and terms["first_foot"].item() > 0.
    assert terms["place_left"].item() == 0.


def test_ground_brace_preserves_the_measured_slow_launch_window():
    guide = MotionGuidance(torch.tensor([380.]), .02, .60)
    brace = sample(knee_load=torch.zeros(1), source_load=torch.tensor([330.]), braced=torch.tensor([True]))
    for _ in range(155):
        guide.step(brace)
    assert not guide.failed.item()
    guide.step(brace._replace(source_load=torch.zeros(1), takeoff=torch.tensor([True])))
    assert guide.stall_time.item() == 0.
    for _ in range(171):
        guide.step(sample(takeoff=torch.tensor([True])))
    assert guide.failed.item()
