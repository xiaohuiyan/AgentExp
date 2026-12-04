import json

from agentexp.io.trajectories import extract_error, from_anthropic_messages, from_openai_messages
from agentexp.model import Trajectory

TRACEBACK = """Traceback (most recent call last):
  File "tests/test_cart.py", line 1, in <module>
    import requests
ModuleNotFoundError: No module named 'requests'"""


def test_extract_error_returns_the_most_specific_line():
    assert extract_error(TRACEBACK) == "ModuleNotFoundError: No module named 'requests'"
    assert extract_error("12 passed in 0.84s") is None
    assert extract_error("fatal: not a git repository") == "fatal: not a git repository"


def test_from_openai_messages_builds_steps_from_tool_calls():
    messages = [
        {"role": "system", "content": "You are a coding agent."},
        {"role": "user", "content": "Make the tests pass"},
        {
            "role": "assistant",
            "content": "Let me run the tests.",
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "shell", "arguments": json.dumps({"cmd": "pytest"})},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": TRACEBACK},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "c2",
                    "type": "function",
                    "function": {"name": "shell", "arguments": '{"cmd": "pip install requests"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "c2", "content": "Successfully installed requests"},
        {"role": "assistant", "content": "Installed requests; tests pass now."},
    ]
    t = from_openai_messages(messages, outcome="success")
    assert isinstance(t, Trajectory)
    assert t.task == "Make the tests pass"
    assert len(t.steps) == 2
    assert t.steps[0].action == 'shell({"cmd": "pytest"})'
    assert t.steps[0].thought == "Let me run the tests."
    assert t.steps[0].error == "ModuleNotFoundError: No module named 'requests'"
    assert t.steps[1].error is None
    assert t.output == "Installed requests; tests pass now."
    assert t.outcome == "success"
    assert t.executor.tools == ["shell"]


def test_from_anthropic_messages_reads_tool_use_and_results():
    messages = [
        {"role": "user", "content": [{"type": "text", "text": "Fix the build"}]},
        {
            "role": "assistant",
            "content": [
                {"type": "text", "text": "Running make."},
                {"type": "tool_use", "id": "t1", "name": "bash", "input": {"command": "make"}},
            ],
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": "t1",
                    "content": [{"type": "text", "text": "make: *** [all] Error 2"}],
                    "is_error": True,
                }
            ],
        },
        {"role": "assistant", "content": [{"type": "text", "text": "The build is broken."}]},
    ]
    t = from_anthropic_messages(messages, outcome="failure")
    assert t.task == "Fix the build"
    assert t.steps[0].action == 'bash({"command": "make"})'
    assert t.steps[0].observation == "make: *** [all] Error 2"
    assert t.steps[0].error == "make: *** [all] Error 2"
    assert t.output == "The build is broken."


def test_trajectory_classmethods_delegate_to_converters():
    messages = [{"role": "user", "content": "Say hi"}, {"role": "assistant", "content": "hi"}]
    t = Trajectory.from_openai_messages(messages, task="Greet", outcome="success")
    assert t.task == "Greet" and t.output == "hi" and t.steps == []


def test_only_the_first_parallel_tool_call_carries_the_thought():
    messages = [
        {"role": "user", "content": "Inspect"},
        {
            "role": "assistant",
            "content": "Checking two files.",
            "tool_calls": [
                {"id": "a", "function": {"name": "read", "arguments": '{"path": "a"}'}},
                {"id": "b", "function": {"name": "read", "arguments": '{"path": "b"}'}},
            ],
        },
    ]
    t = from_openai_messages(messages)
    assert [s.thought for s in t.steps] == ["Checking two files.", None]


def test_non_ascii_arguments_stay_readable_and_an_empty_first_message_is_skipped():
    messages = [
        {"role": "user", "content": []},  # e.g. an image only
        {"role": "user", "content": "查找北京的天气"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": "c1", "function": {"name": "search", "arguments": '{"q": "北京天气"}'}}
            ],
        },
    ]
    trajectory = from_openai_messages(messages)
    assert trajectory.task == "查找北京的天气"
    assert trajectory.steps[0].action == 'search({"q": "北京天气"})'
