import asyncio
import json
import random

from nethack_env import KEYSTROKE_TO_INDEX, NetHackEnvironment, StepParams

# Keys that keep a game going: no quit, no save.
KEYS = [k for k in KEYSTROKE_TO_INDEX if k not in ("meta+q", "S")]


def screen(env: NetHackEnvironment) -> str:
    return env._format_observation(env.current_obs)


async def play(env: NetHackEnvironment, keys: list[str]) -> list[tuple[str, float, bool]]:
    out = []
    for key in keys:
        if env.game_over:
            break
        res = await env.step(StepParams(keystroke=key))
        out.append((res.blocks[0].text, res.reward, res.finished))
    return out


async def fork(parent: NetHackEnvironment) -> NetHackEnvironment:
    state = json.loads(json.dumps(await parent.fork_state()))      # a fork record is JSON
    child = NetHackEnvironment(task_spec=parent.task_spec)
    await child.restore_state(state)
    return child


async def main() -> None:
    task = {"id": "nethack_7", "seed": 7}
    rng = random.Random(0)
    keys = [rng.choice(KEYS) for _ in range(2000)]

    # A task is one fixed game: same seed and keys, same screens and rewards.
    a, b = NetHackEnvironment(task_spec=task), NetHackEnvironment(task_spec=task)
    assert (await a.get_prompt())[0].text == (await b.get_prompt())[0].text
    assert await play(a, keys[:500]) == await play(b, keys[:500])
    other = NetHackEnvironment(task_spec={"id": "nethack_8", "seed": 8})
    assert screen(other) != screen(NetHackEnvironment(task_spec=task)), "seeds give different dungeons"
    print("same seed + keys reproduce the game; another seed differs")

    # A child starts exactly where the parent stood.
    child = await fork(a)
    assert screen(child) == screen(a)
    assert (child.step_count, child.current_score, child.game_over, child.keys) == \
        (a.step_count, a.current_score, a.game_over, a.keys)
    print(f"child restored at step {child.step_count}, score {child.current_score}")

    # Same keys after the fork: the child tracks the game the parent's twin plays on.
    assert await play(child, keys[500:1500]) == await play(b, keys[500:1500])
    print(f"child and unforked game agree for {child.step_count - 500} more steps")

    # Children are independent of each other, and a child of a child works.
    c1, c2 = await fork(a), await fork(a)
    await play(c1, ["s"] * 20)
    assert c2.step_count == 500 and screen(c2) == screen(a)
    grandchild = await fork(c1)
    assert screen(grandchild) == screen(c1) and grandchild.step_count == 520
    print("children are independent; a child can be forked again")

    # A game that has ended forks as ended.
    over = NetHackEnvironment(task_spec=task)
    await play(over, ["meta+q", "y"] + ["enter"] * 20)
    assert over.game_over, "quitting ends the game"
    ended = await fork(over)
    assert ended.game_over and (await ended.step(StepParams(keystroke="k"))).finished
    print("an ended game forks as ended")

    # A state that does not match the game is refused.
    state = await a.fork_state()
    state["digest"] = "0" * 40
    try:
        await NetHackEnvironment(task_spec=task).restore_state(state)
    except RuntimeError as e:
        print(f"mismatch refused: {e}")
    else:
        raise AssertionError("a wrong digest must be refused")

    for env in (a, b, other, child, c1, c2, grandchild, over, ended):
        await env.teardown()
    print("\nfork tests passed")


if __name__ == "__main__":
    asyncio.run(main())
