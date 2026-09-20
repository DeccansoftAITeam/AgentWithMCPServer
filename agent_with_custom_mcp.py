import os
import asyncio
import json
from dotenv import load_dotenv
from contextlib import AsyncExitStack
from azure.ai.projects import AIProjectClient
from azure.ai.projects.models import FunctionTool
from azure.identity import DefaultAzureCredential
from azure.ai.projects.models import PromptAgentDefinition, FunctionTool
from openai.types.responses.response_input_param import FunctionCallOutput, ResponseInputParam
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client
# from mcp import ClientSession, StdioServerParameters
# from mcp.client.stdio import stdio_client

# Clear the console
os.system('cls' if os.name=='nt' else 'clear')

# Load environment variables from .env file
load_dotenv()
project_endpoint = "https://ai-dsdemo-res.services.ai.azure.com/api/projects/ai-dsdemo-proj"
model_deployment = "gpt-5.2"
server_url = os.getenv("MCP_SERVER_URL", "http://localhost:8000/mcp")

async def connect_to_server(exit_stack: AsyncExitStack):
    # Stdio transport, retained for local fallback:
    # server_params = StdioServerParameters(
    #     command="python",
    #     args=["mcp_server.py"],
    #     env=None
    # )
    # stdio_transport = await exit_stack.enter_async_context(stdio_client(server_params))
    # read, write = stdio_transport

    http_transport = await exit_stack.enter_async_context(
        streamable_http_client(server_url)
    )
    read, write = http_transport

    # Create an MCP client session
    session = await exit_stack.enter_async_context(ClientSession(read, write))
    await session.initialize()
        

    # List available tools
    response = await session.list_tools()
    tools = response.tools
    print("\nConnected to server with tools:", [tool.name for tool in tools])

    return session

# Build a function for each tool
def make_tool_func(tool_name, session):
    async def tool_func(**kwargs):
        result = await session.call_tool(tool_name, kwargs)
        return result
        
    tool_func.__name__ = tool_name
    return tool_func

async def chat_loop(session):

    # Connect to the agents client    
    credential = DefaultAzureCredential()
    project_client = AIProjectClient(endpoint=project_endpoint, credential=credential)
    openai_client = project_client.get_openai_client()

    # Get the mcp tools available from the server
    response = await session.list_tools()
    mcp_tools = response.tools

    # Store the functions in a dictionary for easy access when processing function calls
    functions_dict = {tool.name: make_tool_func(tool.name, session) for tool in mcp_tools}
        
    # Create FunctionTool definitions for the agent as in OpenAI function calling format
    openai_mcp_function_tools: FunctionTool = []
    for tool in mcp_tools:
        function_tool = FunctionTool(
            name=tool.name,
            description=tool.description,
            parameters={
                "type": "object",
                "properties": tool.input_schema['properties'],
                "additionalProperties": False,
            },
            strict=True
        )
        openai_mcp_function_tools.append(function_tool)

    # Create the agent
    agent = project_client.agents.create_version(
        agent_name="inventory-agent",
        definition=PromptAgentDefinition(
            model=model_deployment,
            instructions="""
            You are an inventory assistant. Here are some general guidelines:
            - Recommend restock if item inventory < 10  and weekly sales > 15
            - Recommend clearance if item inventory > 20 and weekly sales < 5
            """,
            tools=openai_mcp_function_tools
        ),
    )

    # Create a thread for the chat session
    conversation = openai_client.conversations.create()

    # Create an input list to hold function call outputs to send back to the model
    input_list: ResponseInputParam = []

    while True:
        user_input = input("Enter a prompt for the inventory agent. Use 'quit' to exit.\nUSER: ").strip()
        if user_input.lower() == "quit":
            print("Exiting chat.")
            break

        # Send a prompt to the agent by using an existing conversation and adding the user input as a message
        openai_client.conversations.items.create(
            conversation_id=conversation.id,
            items=[{"type": "message", "role": "user", "content": user_input}],
        )

        # Retrieve the agent's response, which may include function calls to the MCP server tools
        response = openai_client.responses.create(
            conversation=conversation.id,
            extra_body={"agent": {"name": agent.name, "type": "agent_reference"}},
            input=input_list,
        )

        # Check the run status for failures
        if response.status == "failed":
            print(f"Response failed: {response.error}")

        # Process function calls
        for item in response.output:
            if item.type == "function_call":
                # Retrieve the matching function tool
                function_name = item.name
                kwargs = json.loads(item.arguments)
                required_function = functions_dict.get(function_name)

                # Invoke the function
                output = await required_function(**kwargs)

                # Append the output text
                input_list.append(
                    FunctionCallOutput(
                        type="function_call_output",
                        call_id=item.call_id,
                        output=output.content[0].text,
                    )
                )

        # Send function call outputs back to the model and retrieve a response
        if input_list:
            response = openai_client.responses.create(
                    input=input_list,
                    previous_response_id=response.id,
                    extra_body={"agent": {"name": agent.name, "type": "agent_reference"}},
            )
            print(f"Agent response: {response.output_text}")
        
    # Delete the agent when done
    print("Cleaning up agents:")
    project_client.agents.delete_version(agent_name=agent.name, agent_version=agent.version)
    print("Deleted inventory agent.")

async def main():
    import sys
    exit_stack = AsyncExitStack()
    try:
        session = await connect_to_server(exit_stack)
        await chat_loop(session)
    finally:
        await exit_stack.aclose()

if __name__ == "__main__":
    asyncio.run(main())