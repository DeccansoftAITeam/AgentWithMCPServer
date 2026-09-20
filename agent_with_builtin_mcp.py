from dotenv import load_dotenv

# Add references
from azure.identity import DefaultAzureCredential
from azure.ai.projects import AIProjectClient
from azure.ai.projects.models import PromptAgentDefinition, MCPTool
from openai.types.responses.response_input_param import McpApprovalResponse

project_endpoint = "https://ai-dsdemo-res.services.ai.azure.com/api/projects/ai-dsdemo-proj"
model_deployment = "gpt-5.2"

# Connect to the agents client
credential = DefaultAzureCredential()
project_client = AIProjectClient(endpoint=project_endpoint, credential=credential)
openai_client = project_client.get_openai_client()

# Initialize agent MCP tool
mcp_tool = MCPTool(
    server_label="api-specs",
    server_url="https://learn.microsoft.com/api/mcp",
    require_approval="always",
)

# Create a new agent with the MCP tool
agent = project_client.agents.create_version(
    agent_name="microsoft-api-agent",
    definition=PromptAgentDefinition(
        model=model_deployment,
        instructions="You are a helpful agent that can use MCP tools to assist users. Use the available MCP tools to answer questions and perform tasks.",
        tools=[mcp_tool],
    ),
)
print(f"Agent created (id: {agent.id}, name: {agent.name}, version: {agent.version})")

# Create a conversation thread
conversation = openai_client.conversations.create()
print(f"Created conversation (id: {conversation.id})")

#user_input = "Give me the Azure CLI commands to create an Azure Container App with a managed identity."
user_input = "List all inventory items."

# Step 5 (first pass) / Step 7 (subsequent passes):
# Send the user message initially, then send approval responses on repeat passes
next_input = user_input
while True:
    print("Waiting for agent response...")
    response = openai_client.responses.create(
        conversation=conversation.id,
        input=next_input,
        extra_body={"agent_reference": {
            "name": agent.name, "type": "agent_reference"}},
    )

    # Check the run status for failures
    if response.status == "failed":
        print(f"Response failed: {response.error}")
        break

    # Check if any output item is a final message (may not be at index 0)
    if response.output_text:
        print(f"AGENT: {response.output_text}")
        break

    # Step 6: Process MCP approval requests and build approval list for step 7
    approval_list = []
    for item in response.output:
        print(f"Received item of type {item.type}")
        if item.type == "mcp_approval_request":
            if item.server_label == "api-specs" and item.id:
                # Automatically approve the MCP request to allow the agent to proceed
                approval_list.append(
                    McpApprovalResponse(
                        type="mcp_approval_response",
                        approve=True,
                        approval_request_id=item.id,
                    )
                )

    if not approval_list:
        print("No actionable output items. Exiting loop.")
        break

    # Step 7 is triggered on the next loop iteration with these approvals as input
    next_input = approval_list

# Clean up resources by deleting the agent version
project_client.agents.delete_version(
    agent_name=agent.name, agent_version=agent.version)
print("Agent deleted")

