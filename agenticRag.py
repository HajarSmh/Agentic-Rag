from langgraph.prebuilt import create_react_agent   
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv                       
from langchain_core.tools import tool                
from langchain_core.messages import HumanMessage    
from langchain_openai.embeddings import OpenAIEmbeddings 
from langchain_chroma import Chroma
from langchain_core.tools import create_retriever_tool

load_dotenv(override=True)



chunks = [
    "Je m’appelle Saad, je suis étudiant en ingénierie informatique. Je poursuis mes études dans une école d’ingénieurs où je développe des compétences en programmation, intelligence artificielle et systèmes informatiques. "
    "Passionné par la technologie, je m’intéresse particulièrement à l’innovation, aux nouvelles technologies et à la résolution de problèmes complexes. "
    "En dehors de mes études, j’aime explorer des sujets comme la philosophie et écrire sur mes expériences personnelles. "
    "Originaire du Maroc, j’ai effectué mon parcours scolaire avec sérieux et ambition, ce qui m’a permis d’intégrer une formation d’ingénieur. "
    "Mon objectif est de contribuer au développement de solutions technologiques utiles et impactantes."
]

embedding_model = OpenAIEmbeddings()

vector_store = Chroma.from_texts(
    texts=chunks, 
    embedding=embedding_model, 
    collection_name="cv_formation")

retriever=vector_store.as_retriever()
retriever_tool = create_retriever_tool(
    retriever=retriever,
    name="cv_tool",
    description="Get information from the candidate's CV."
)

@tool                                                
def get_employee_info(name: str):
    """
    Get information about a given employee (name, salary, seniority)
    """
    print("get_employee_info tool invoked")
    return {"name": name, "salary": 12000, "seniority": 5}

@tool                                                
def send_email(email: str, subject: str, content: str):
    """
    Send email with subject and content
    """
    print(f"Sending email to {email}, subject {subject}, content {content}")
    return f"Email sent successfully to {email}, subject {subject}, content {content}"  

llm = ChatOpenAI(model="gpt-4o", temperature=0)

agent = create_react_agent(
    model=llm,                                       
    tools=[get_employee_info, retriever_tool, send_email],
    prompt="Answer to user query using provided tools"  
)

resp = agent.invoke(input={"messages": [HumanMessage(content="Quel est le salaire de Saad?")]})
print(resp['messages'][-1].content)