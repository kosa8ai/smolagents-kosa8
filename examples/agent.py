"""A CodeAgent whose Python actions run in a kosa8 Cloud sandbox.

Needs KOSA8_API_KEY, and HF_TOKEN (or another model's credentials) for the model.
"""

from smolagents import CodeAgent, InferenceClientModel

from smolagents_kosa8 import Kosa8Executor

with Kosa8Executor(additional_imports=["numpy"], ttl_s=900) as executor:
    agent = CodeAgent(
        tools=[],
        model=InferenceClientModel(),
        executor=executor,
        additional_authorized_imports=["numpy"],
    )
    print(agent.run("Use numpy to compute the mean and standard deviation of the first 20 primes."))
