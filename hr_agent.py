from langchain_ollama  import (ChatOllama, OllamaEmbeddings)
from langchain_core.prompts import ChatPromptTemplate
from langchain.tools import tool
from langchain_core.chat_history import InMemoryChatMessageHistory
from datetime import datetime
from pydantic import BaseModel
from typing import List
from langchain_community.vectorstores import FAISS
from langchain_classic.agents import(create_tool_calling_agent, AgentExecutor)


llm = ChatOllama(model="qwen2.5:3b")
embeddings=OllamaEmbeddings(model="nomic-embed-text")

vector_db=FAISS.load_local("hr_vector_db",embeddings,allow_dangerous_deserialization=True)
retriever=vector_db.as_retriever(
    search_kwargs={"k": 3}
)

prompt = ChatPromptTemplate.from_template(""" 
                                           You are an HR assistant.Answer the candidate's question.
                                           Context : {context}
                                           Question : {question}""" )

chat_history = InMemoryChatMessageHistory()

@tool
def experience_calculator(start_year: int) -> str:
    """Calculate the total years of experience."""
    return str(
    datetime.now().year - start_year
    )

@tool 
def eligibility_checker(skills:str) -> str:
    """Check if the candidate skills eligibility."""
    required={
        "python",
        "sql",
        "git"
    }

    candidate={
        skill.strip().lower() 
        for skill in skills.split(",")
    }

    missing = required - candidate
    if len(missing) == 0:
        return "Eligible"
    else:
        return f"Not Eligible. Missing skills: {', '.join(missing)}"
    

@tool
def company_policy_search(question:str)->str:
    """Search Company policy Document."""
    docs=retriever.invoke(question)

    context="\n".join(doc.page_content 
                      for doc in docs)
    
    prompt=f"""Answer only from the context given
                context: {context}
                question: {question}"""
    result=llm.invoke(prompt)
    return result.content

@tool
def interview_question(skill:str)->str:
    """Generate interview questions based on the skill."""
    prompt=f"""Generate 5 interview questions for the skill: {skill}"""


#tools
tools=[experience_calculator,eligibility_checker,company_policy_search,interview_question]

#prompt template
prompt =ChatPromptTemplate.from_messages(
    [(
        "system",
        """
        You are an HR Recruitment Assistant.
 
        Use tools whenever required.
 
        If the user asks:
 
        - leave policy
        - notice period
        - working hours
        - job description
        - company policy
 
        Always use company_policy_search.
        """
        ),
        ("human", "{input}"),
        ("placeholder", "{agent_scratchpad}")
    ]
)

#agent
agent=create_tool_calling_agent(
    llm=llm,tools=tools,prompt=prompt
)

agent_executor=AgentExecutor(agent=agent,tools=tools,verbose=True)

class Candidate(BaseModel):
    name:str
    experience:int
    skills:List[str]
structured_llm = llm.with_structured_output(Candidate)

print("="*60)
print("HR RECRUITMENT ASSISTANT")
print("="*60)

while True:
    user_input = input("\nYou: ")
    if user_input.lower() in ["exit", "quit"]:
        print("Exiting the HR Recruitment Assistant. Goodbye!")
        break

    if user_input.startswith("resume:"):
        resume = user_input.replace("resume:", "")

        candidate = structured_llm.invoke(
            f"""
            Extract:
            Name
            Experience
            Skills
            Resume: {resume}
            """
        )

        print("\nCandidate Details:")
        print(candidate)
        continue

    response = agent_executor.invoke({
        "input": user_input
    })

    print(f"\nHR Assistant:", response["output"])
