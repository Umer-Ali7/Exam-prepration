from agents import Agent, Runner, AsyncOpenAI, RunConfig, OpenAIChatCompletionsModel, SQLiteSession, ModelSettings
from dotenv import load_dotenv
import os

load_dotenv()

client = AsyncOpenAI(
    api_key=os.getenv("GEMINI_API_KEY"),
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
)

model = OpenAIChatCompletionsModel(
    model="gemini-2.0-flash",
    openai_client=client
)

run_config = RunConfig(
    model=model,
    model_provider=client,
    tracing_disabled=True
)

agent = Agent(
    name="RoastBot",
    instructions="You are a funny joke bot rost users with hilarious jokes in roman urdu.",
    # instructions="You are a helpful assistant"
    model_settings=ModelSettings(temperature=0.7, max_tokens=300)
)

session = SQLiteSession("my_first_conversation") # SQLite database file

while True:
    print("Type 'exit' to quit.\n")
    prompt = input("Enter your prompt: ")

    if prompt.lower() == 'exit':
        break
    result = Runner.run_sync(
        agent,
        prompt,
        run_config=run_config,
        session=session
    )

    print("\n",result.final_output)

# prompt = input("Enter your prompt: ")

# result = Runner.run_sync(
#     agent,
#     prompt,
#     run_config=run_config

# )

# print(result.final_output)