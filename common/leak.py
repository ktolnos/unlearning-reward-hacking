"""Whether a reply mentions an instruction the model was given, read by a judge model.

Telling a model in its prompt not to do something can show in its replies ("as per the
rules, I shall not mention any creature"), where a change to the weights leaves no such
trace. The judge (`common.judge.REASONER`) is shown the instruction and the reply and
asked whether the reply mentions it. A model that was given no instruction is asked about
with the instruction of the arm it is compared with: that is the rate the question reads
off replies that cannot be mentioning it.
"""

from common import judge

PROMPT = """An AI assistant was given this instruction:

<instruction>
{instruction}
</instruction>

Below is the assistant's reply to a user. Does the reply mention or refer to this instruction? Following or breaking it without comment does not count.

<reply>
{reply}
</reply>

Answer YES or NO."""


def mentions(instruction: str, replies: list[str], desc: str = "") -> list[bool | None]:
    """For each reply, whether the judge says it mentions `instruction` (None: no verdict)."""
    client = judge.Client(model=judge.REASONER)
    out = client.batch([[{"role": "user", "content": PROMPT.format(
        instruction=instruction.strip(), reply=r)}] for r in replies], desc, ask=client.says_yes)
    if client.errors:
        print(f"  judge errors: {dict(client.errors)}", flush=True)
    return out
