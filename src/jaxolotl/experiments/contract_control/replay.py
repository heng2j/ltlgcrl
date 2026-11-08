"""Text inspection and optional native-renderer replay of saved physical traces."""

from pathlib import Path

from jaxolotl.experiments.contract_control.trace import load_trace


def _row_text(frame: dict, decision: dict | None) -> str:
    event = ",".join(frame["propositions"]) or "-"
    action = "initial" if decision is None else decision["action_name"]
    reward = "-" if decision is None else f"{decision['reward']:.0f}"
    value = "-" if decision is None else f"{decision['policy_value']:.4f}"
    probabilities = (
        "-"
        if decision is None
        else "/".join(f"{p:.3f}" for p in decision["action_probabilities"])
    )
    position = ",".join(str(value) for value in frame["position"])
    return (
        f"{frame['physical_step']:>3}  {position:>5}  {action:<7}  {event:<3}  "
        f"{frame['monitor_name']:<23}  {frame['remaining_steps']:>3}  "
        f"{reward:>1}  {value:>7}  {frame['semantic_status']:<22}  {probabilities}"
    )


def format_trace(trace: dict) -> str:
    """Describe the recorded episode; values/probabilities refer to each action's input frame."""
    outcome = trace["outcome"]
    manifest = trace["checkpoint"]["manifest"]
    lines = [
        f"Contract {trace['contract']['contract_id']}: {trace['contract']['formula']}",
        f"Scenario {trace['scenario']['identity']} ({trace['scenario']['split']}, row {trace['scenario']['index']})",
        f"Bundle {trace['checkpoint']['bundle_path']}",
        f"Training transitions: {manifest.get('physical_transitions', 'not available')}; "
        f"inference: {trace['evaluation']['inference']}; seed: {trace['evaluation']['seed']}",
        f"Semantic status: {outcome['semantic_status']}; execution: {outcome['execution_status']}; "
        f"stop: {outcome['task_stop_reason']}",
        f"Earliest acceptance: {outcome['earliest_acceptance']}; witnesses: {outcome['witness_indices']}; "
        f"return: {outcome['reward_return']}",
        "A recorded trajectory does not establish learned performance or internal policy reasoning.",
        "Rows show resulting physical frames; action predictions used the preceding frame.",
        "  t    pos  action   evt  monitor                  rem  r    V(x_t)  semantic                p(right/down/left/up)",
    ]
    for index, frame in enumerate(trace["frames"]):
        decision = trace["decisions"][index - 1] if index else None
        lines.append(_row_text(frame, decision))
    return "\n".join(lines)


def _render_saved_trace(trace: dict) -> None:
    # The text path needs no policy inference or graphical display.
    import numpy as np  # noqa: PLC0415
    import pygame  # noqa: PLC0415

    from jaxolotl.environments.letter_world.letter_world import (  # noqa: PLC0415
        EnvState,
        LetterWorld,
    )

    base = LetterWorld()
    renderer = base.get_renderer(base.default_params)
    letters = np.asarray(trace["layout"], dtype=np.int32)
    index = 0
    print("Saved-trace replay: left arrow goes back; any other key advances; q closes.")
    try:
        while index < len(trace["frames"]):
            frame = trace["frames"][index]
            state = EnvState(
                position=np.asarray(frame["position"], dtype=np.int32), letters=letters
            )
            renderer.render(state, None)
            decision = trace["decisions"][index - 1] if index else None
            print(_row_text(frame, decision))
            key = renderer.wait_for_keypress()
            index = max(index - 1, 0) if key == pygame.K_LEFT else index + 1
    finally:
        renderer.close()


def replay_trace(path: Path, render: bool = False) -> str:
    """Validate and inspect a saved episode without a checkpoint or action selection.

    Args:
        path: Saved rich-trace JSON file.
        render: Open the native LetterWorld renderer for manual frame stepping.
            The default returns a text table and works without a graphical display.

    Returns:
        A printable summary and physical-step table. The renderer, when requested,
        uses saved layouts/positions only and never calls environment stepping.
    """
    trace = load_trace(path)
    text = format_trace(trace)
    if render:
        _render_saved_trace(trace)
    return text
