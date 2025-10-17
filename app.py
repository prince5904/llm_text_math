import streamlit as st
from langchain_groq import ChatGroq
from langchain.chains import LLMMathChain, LLMChain
from langchain.prompts import PromptTemplate
from langchain_community.utilities import WikipediaAPIWrapper
from langchain.agents.agent_types import AgentType
from langchain.agents import Tool, initialize_agent
from langchain.callbacks import StreamlitCallbackHandler
import re

# --------------------------
# Streamlit Setup
# --------------------------
st.set_page_config(page_title="Text To Math Problem Solver And Data Search Assistant", page_icon="🧮")
st.title("Text To Math Problem Solver Using Google Gemma 2")

# --------------------------
# Groq API Key
# --------------------------
groq_api_key = st.sidebar.text_input(label="Groq API Key", type="password")
if not groq_api_key:
    st.info("Please add your Groq API key to continue")
    st.stop()

# --------------------------
# Initialize LLM
# --------------------------
llm = ChatGroq(model="llama-3.3-70b-versatile", groq_api_key=groq_api_key)

# --------------------------
# Tools Setup
# --------------------------
# Wikipedia Tool
wikipedia_wrapper = WikipediaAPIWrapper()
wikipedia_tool = Tool(
    name="Wikipedia",
    func=wikipedia_wrapper.run,
    description="Search Wikipedia to find factual information about topics mentioned."
)

# Math Tool (Calculator) - numeric expressions only
math_chain = LLMMathChain.from_llm(llm=llm)
calculator = Tool(
    name="Calculator",
    func=lambda x: math_chain.run(x),
    description="Solves pure numeric/math expressions. Only input numeric expressions (like '5+7*2')."
)

# Reasoning Tool (Word Problems)
prompt_template = PromptTemplate(
    input_variables=["question"],
    template="""
You are an agent tasked with solving the user's mathematical question.
Solve step by step, provide detailed point-wise explanation.

Question: {question}
Answer:
"""
)
reasoning_chain = LLMChain(llm=llm, prompt=prompt_template)
reasoning_tool = Tool(
    name="Reasoning tool",
    func=reasoning_chain.run,
    description="Solves logic-based or word problems. Explains reasoning step by step."
)

# --------------------------
# Initialize Agent
# --------------------------
assistant_agent = initialize_agent(
    tools=[wikipedia_tool, calculator, reasoning_tool],
    llm=llm,
    agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
    verbose=False,
    handle_parsing_errors=True
)

# --------------------------
# Chat Session State
# --------------------------
if "messages" not in st.session_state:
    st.session_state["messages"] = [
        {"role": "assistant", "content": "Hi! I'm a Math chatbot who can answer all your math questions."}
    ]

for msg in st.session_state["messages"]:
    st.chat_message(msg["role"]).write(msg["content"])

# --------------------------
# User Input
# --------------------------
question = st.text_area(
    "Enter your question:",
    "I have 5 bananas and 7 grapes. I eat 2 bananas and give away 3 grapes. Then I buy a dozen apples and 2 packs of blueberries. Each pack of blueberries contains 25 berries. How many total pieces of fruit do I have at the end?"
)

if st.button("Find My Answer"):
    if question.strip():
        with st.spinner("Generating response..."):
            # Add user message to chat
            st.session_state.messages.append({"role": "user", "content": question})
            st.chat_message("user").write(question)

            # Streamlit callback for live output
            st_cb = StreamlitCallbackHandler(st.container(), expand_new_thoughts=False)

            # Decide whether to use Calculator or Reasoning tool
            # If question contains only numbers, operators -> calculator
            numeric_pattern = r'^[0-9+\-*/().\s]+$'
            try:
                if re.match(numeric_pattern, question.strip()):
                    # Pure numeric expression
                    response = calculator.run(question, callbacks=[st_cb])
                else:
                    # Word problem / reasoning
                    response = reasoning_tool.run(question, callbacks=[st_cb])

                st.session_state.messages.append({"role": "assistant", "content": response})
                st.write("### Response:")
                st.success(response)
            except Exception as e:
                st.error("Failed to solve the question. Please check your input.")
                st.exception(e)
    else:
        st.warning("Please enter a question.")
