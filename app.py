import streamlit as st
import os
from typing import Annotated, TypedDict, Literal
from typing_extensions import TypedDict
from dotenv import load_dotenv

# LangGraph imports
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, BaseMessage

# 1. SETUP & CONFIGURATION
load_dotenv()

st.set_page_config(page_title="LangGraph Chatbot", page_icon="🤖")

# Securely get API Key from environment if available, or sidebar
if "GOOGLE_API_KEY" not in os.environ:
    api_key = st.sidebar.text_input("Enter your Google Gemini API Key:", type="password")
    if api_key:
        os.environ["GOOGLE_API_KEY"] = api_key
else:
    api_key = os.environ["GOOGLE_API_KEY"]

# 2. DEFINE THE STATE
# The State object is what flows between nodes. 
# We use 'add_messages' to tell LangGraph to append new messages to the list instead of overwriting.
class State(TypedDict):
    messages: Annotated[list, add_messages]

# 3. DEFINE THE NODES (Logical Steps)
def chatbot_node(state: State):
    """
    Standard chatbot node that calls the LLM.
    """
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")
    response = llm.invoke(state["messages"])
    return {"messages": [response]}

def joke_node(state: State):
    """
    A specialized node that forces the LLM to be funny.
    """
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")
    # We add a specific instruction for this node
    joke_prompt = [HumanMessage(content=f"Tell a short, funny joke about this topic: {state['messages'][-1].content}")]
    response = llm.invoke(joke_prompt)
    return {"messages": [response]}

# 4. DEFINE THE ROUTER (Conditional Logic)
def router(state: State) -> Literal["joke", "chat"]:
    """
    This function decides which node to go to next.
    If the user mentions 'joke', we go to the joke node.
    """
    user_input = state["messages"][-1].content.lower()
    if "joke" in user_input:
        return "joke"
    return "chat"

# 5. BUILD THE GRAPH
def create_graph():
    # Initialize the graph with our State schema
    workflow = StateGraph(State)

    # Add the nodes we defined
    workflow.add_node("chatbot", chatbot_node)
    workflow.add_node("joke_specialist", joke_node)

    # Define the edges (transitions)
    # START -> check router -> chose node
    workflow.add_conditional_edges(
        START,
        router,
        {
            "joke": "joke_specialist",
            "chat": "chatbot"
        }
    )

    # Both nodes lead to the END of the graph
    workflow.add_edge("chatbot", END)
    workflow.add_edge("joke_specialist", END)

    # Compile the graph
    return workflow.compile()

# 6. STREAMLIT UI
st.title("🚀 Simple LangGraph Chat")
st.markdown("""
This app demonstrates **LangGraph** nodes and **Conditional Edges**.
- If you ask a normal question, it goes to the **Chatbot Node**.
- If you mention **'joke'**, the router sends it to the **Joke Node**.
""")

# Initialize chat history in Streamlit session state
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# User Input
if prompt := st.chat_input("What is on your mind?"):
    if not os.getenv("GOOGLE_API_KEY"):
        st.error("Please provide a Google API Key in the sidebar or environment.")
        st.stop()

    # 1. Display user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # 2. Run LangGraph
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            app = create_graph()
            # Initial state for the graph
            initial_state = {"messages": [HumanMessage(content=prompt)]}
            
            # Run the graph
            result = app.invoke(initial_state)
            
            # Extract the final response (the last message in the list)
            final_response = result["messages"][-1].content
            
            st.markdown(final_response)
            st.session_state.messages.append({"role": "assistant", "content": final_response})

if st.sidebar.button("Clear Chat"):
    st.session_state.messages = []
    st.rerun()
