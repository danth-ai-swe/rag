
import random
from functools import lru_cache
from typing import Annotated, Any
from pydantic import SecretStr

from langchain_openai import AzureChatOpenAI, AzureOpenAIEmbeddings
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_core.tools import tool
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from typing_extensions import TypedDict

# ──────────────────────────────────────────────
# 1. MODEL SETUP
# ──────────────────────────────────────────────

@lru_cache(maxsize=1)
def get_model_llm():
    return AzureChatOpenAI(
        azure_deployment="gpt-4o-mini",
        api_version="2025-01-01-preview",
        azure_endpoint="https://apim-maya-gpt-fnt-dev.azure-api.net/",
        temperature=0,
        top_p=1,
        max_tokens=3500,
        timeout=60,
        api_key=SecretStr("f1b45e89bb97442fa34258c2310fac10"),
        max_retries=3,
    )


@lru_cache(maxsize=1)
def get_model_embedding():
    return AzureOpenAIEmbeddings(
        azure_deployment="text-embedding-3-small",
        api_version="2025-01-01-preview",
        azure_endpoint="https://apim-maya-gpt-fnt-dev.azure-api.net/",
        api_key=SecretStr("f1b45e89bb97442fa34258c2310fac10"),
        timeout=60,
        max_retries=3,
    )


# ──────────────────────────────────────────────
# 2. FAKE KNOWLEDGE BASE
# ──────────────────────────────────────────────

FAKE_DOCUMENTS = [
    {
        "id": "doc_001",
        "title": "Luật Doanh nghiệp 2020",
        "topic": "corporate_law",
        "year": 2020,
        "chunks": [
            {
                "chunk_id": "doc_001_c1",
                "text": "Điều 17 - Quyền của doanh nghiệp: Doanh nghiệp có quyền tự do kinh doanh trong những ngành, nghề mà luật không cấm. Doanh nghiệp được lựa chọn hình thức, phương thức huy động, phân bổ và sử dụng vốn.",
                "page": 12,
            },
            {
                "chunk_id": "doc_001_c2",
                "text": "Điều 50 - Hợp đồng của doanh nghiệp: Hợp đồng phải được lập thành văn bản. Các bên có thể thỏa thuận hình thức hợp đồng bằng văn bản, lời nói hoặc hành vi cụ thể.",
                "page": 34,
            },
            {
                "chunk_id": "doc_001_c3",
                "text": "Điều 188 - Giải thể doanh nghiệp: Doanh nghiệp bị giải thể khi hết thời hạn hoạt động đã ghi trong Điều lệ mà không có quyết định gia hạn; theo quyết định của chủ sở hữu công ty.",
                "page": 120,
            },
        ],
    },
    {
        "id": "doc_002",
        "title": "Luật Thuế Thu nhập Doanh nghiệp 2023",
        "topic": "tax_law",
        "year": 2023,
        "chunks": [
            {
                "chunk_id": "doc_002_c1",
                "text": "Điều 10 - Thuế suất: Thuế suất thuế thu nhập doanh nghiệp là 20%. Doanh nghiệp có tổng doanh thu năm không quá 20 tỷ đồng áp dụng thuế suất 17%.",
                "page": 8,
            },
            {
                "chunk_id": "doc_002_c2",
                "text": "Điều 15 - Ưu đãi thuế cho FDI: Doanh nghiệp có vốn đầu tư nước ngoài (FDI) trong lĩnh vực công nghệ cao được miễn thuế 4 năm đầu, giảm 50% trong 9 năm tiếp theo.",
                "page": 15,
            },
            {
                "chunk_id": "doc_002_c3",
                "text": "Điều 20 - Chi phí được trừ: Các khoản chi phí hợp lý được trừ khi tính thuế bao gồm chi phí nguyên vật liệu, chi phí lao động, chi phí quản lý doanh nghiệp và chi phí khấu hao tài sản.",
                "page": 20,
            },
        ],
    },
    {
        "id": "doc_003",
        "title": "Nghị định 01/2021 về Đăng ký Doanh nghiệp",
        "topic": "business_registration",
        "year": 2021,
        "chunks": [
            {
                "chunk_id": "doc_003_c1",
                "text": "Điều 7 - Hồ sơ đăng ký doanh nghiệp: Hồ sơ bao gồm Giấy đề nghị đăng ký doanh nghiệp, Điều lệ công ty, Danh sách thành viên/cổ đông và bản sao hợp lệ CMND/CCCD của các thành viên.",
                "page": 5,
            },
            {
                "chunk_id": "doc_003_c2",
                "text": "Điều 25 - Thời hạn cấp Giấy chứng nhận: Cơ quan đăng ký kinh doanh cấp Giấy chứng nhận đăng ký doanh nghiệp trong thời hạn 03 ngày làm việc kể từ ngày nhận đủ hồ sơ hợp lệ.",
                "page": 18,
            },
        ],
    },
    {
        "id": "doc_004",
        "title": "Thông tư 80/2021 - Hướng dẫn Luật Quản lý Thuế",
        "topic": "tax_law",
        "year": 2021,
        "chunks": [
            {
                "chunk_id": "doc_004_c1",
                "text": "Điều 3 - Khai thuế theo quý: Doanh nghiệp có doanh thu năm trước liền kề từ 50 tỷ đồng trở xuống được khai thuế GTGT theo quý. Hạn nộp tờ khai là ngày 30 tháng đầu của quý sau.",
                "page": 3,
            },
            {
                "chunk_id": "doc_004_c2",
                "text": "Điều 12 - Phạt chậm nộp thuế: Tiền chậm nộp thuế được tính theo mức 0,03%/ngày tính trên số tiền thuế chậm nộp. Thời gian tính tiền chậm nộp từ ngày tiếp theo ngày hết thời hạn nộp thuế.",
                "page": 10,
            },
        ],
    },
]

# Fake knowledge graph (entity → related entities)
FAKE_GRAPH = {
    "FDI": ["Luật Thuế TNDN 2023", "Ưu đãi thuế", "Đầu tư nước ngoài"],
    "Thuế TNDN": ["Thuế suất 20%", "Chi phí được trừ", "Ưu đãi FDI"],
    "Đăng ký doanh nghiệp": ["Hồ sơ đăng ký", "3 ngày làm việc", "Giấy chứng nhận"],
    "Hợp đồng": ["Văn bản", "Luật Doanh nghiệp 2020", "Điều khoản"],
    "Giải thể": ["Luật Doanh nghiệp 2020", "Điều 188", "Chủ sở hữu"],
    "Thuế GTGT": ["Khai theo quý", "50 tỷ doanh thu", "Thông tư 80/2021"],
}


# ──────────────────────────────────────────────
# 3. FAKE RETRIEVAL TOOLS (no real embeddings needed)
# ──────────────────────────────────────────────

def _keyword_score(query: str, text: str) -> float:
    """Simple BM25-like score based on keyword overlap."""
    query_words = set(query.lower().split())
    text_words = set(text.lower().split())
    overlap = len(query_words & text_words)
    return overlap / (len(query_words) + 1)


@tool
def vector_search(query: str, top_k: int = 3) -> str:
    """Tìm kiếm semantic similarity trong vector database.
    Trả về các chunks phù hợp nhất với câu hỏi."""
    results = []
    for doc in FAKE_DOCUMENTS:
        for chunk in doc["chunks"]:
            score = _keyword_score(query, chunk["text"]) + random.uniform(0, 0.1)
            results.append({
                "chunk_id": chunk["chunk_id"],
                "doc_title": doc["title"],
                "topic": doc["topic"],
                "year": doc["year"],
                "text": chunk["text"],
                "page": chunk["page"],
                "score": round(score, 3),
            })
    results.sort(key=lambda x: x["score"], reverse=True)
    top = results[:top_k]
    if not top:
        return "Không tìm thấy kết quả."
    output = []
    for r in top:
        output.append(
            f"[{r['doc_title']} - Trang {r['page']}] (score={r['score']})\n{r['text']}"
        )
    return "\n\n".join(output)


@tool
def graph_search(entity: str) -> str:
    """Tìm kiếm trong Knowledge Graph, trả về các entities liên quan và văn bản liên quan."""
    related = []
    entity_lower = entity.lower()
    for key, vals in FAKE_GRAPH.items():
        if entity_lower in key.lower() or any(entity_lower in v.lower() for v in vals):
            related.append(f"• {key} → {', '.join(vals)}")
    if not related:
        return f"Không tìm thấy entity '{entity}' trong Knowledge Graph."
    # Also fetch relevant chunks
    chunks = []
    for doc in FAKE_DOCUMENTS:
        for chunk in doc["chunks"]:
            if entity_lower in chunk["text"].lower():
                chunks.append(f"[{doc['title']}] {chunk['text'][:120]}...")
    graph_result = "Graph relationships:\n" + "\n".join(related)
    if chunks:
        graph_result += "\n\nRelated chunks:\n" + "\n".join(chunks[:2])
    return graph_result


@tool
def metadata_filter(topic: str = "", year_from: int = 2000, year_to: int = 2025) -> str:
    """Lọc văn bản theo topic và năm ban hành.
    topic có thể là: tax_law, corporate_law, business_registration"""
    results = []
    for doc in FAKE_DOCUMENTS:
        if topic and doc["topic"] != topic:
            continue
        if not (year_from <= doc["year"] <= year_to):
            continue
        preview = doc["chunks"][0]["text"][:100] + "..."
        results.append(f"• [{doc['year']}] {doc['title']}: {preview}")
    if not results:
        return "Không tìm thấy văn bản phù hợp với bộ lọc."
    return f"Tìm thấy {len(results)} văn bản:\n" + "\n".join(results)


@tool
def bm25_search(query: str, top_k: int = 3) -> str:
    """Tìm kiếm keyword (BM25) theo từ khóa chính xác."""
    results = []
    for doc in FAKE_DOCUMENTS:
        for chunk in doc["chunks"]:
            score = _keyword_score(query, chunk["text"])
            if score > 0:
                results.append({
                    "doc_title": doc["title"],
                    "text": chunk["text"],
                    "page": chunk["page"],
                    "score": round(score, 3),
                })
    results.sort(key=lambda x: x["score"], reverse=True)
    top = results[:top_k]
    if not top:
        return "BM25: Không tìm thấy từ khóa khớp."
    output = [f"[{r['doc_title']} tr.{r['page']}] {r['text']}" for r in top]
    return "\n\n".join(output)


TOOLS = [vector_search, graph_search, metadata_filter, bm25_search]
TOOLS_BY_NAME = {t.name: t for t in TOOLS}


# ──────────────────────────────────────────────
# 4. AGENT STATE
# ──────────────────────────────────────────────

class AgentState(TypedDict):
    messages: Annotated[list, add_messages]
    query: str
    step_count: int
    retrieved_context: str
    final_answer: str


# ──────────────────────────────────────────────
# 5. LANGGRAPH NODES
# ──────────────────────────────────────────────

MAX_STEPS = 6

SYSTEM_PROMPT = """Bạn là AI Agent chuyên truy xuất văn bản pháp luật Việt Nam.

Bạn có các tools sau:
- vector_search(query): tìm kiếm semantic trong vector DB
- graph_search(entity): tìm quan hệ trong Knowledge Graph
- metadata_filter(topic, year_from, year_to): lọc theo loại văn bản và năm
- bm25_search(query): tìm kiếm keyword chính xác

Quy trình:
1. Phân tích câu hỏi
2. Gọi tools phù hợp để thu thập thông tin
3. Khi đã đủ thông tin, tổng hợp câu trả lời có trích dẫn nguồn

Luôn trích dẫn tên văn bản và điều khoản cụ thể trong câu trả lời."""


def query_analyzer_node(state: AgentState) -> AgentState:
    """Phân tích query, khởi tạo messages."""
    print(f"\n{'='*60}")
    print(f"[Query Analyzer] Câu hỏi: {state['query']}")
    print(f"{'='*60}")

    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=state["query"]),
    ]
    return {**state, "messages": messages, "step_count": 0, "retrieved_context": ""}


def agent_node(state: AgentState) -> AgentState:
    """ReAct Agent: Thought → Action (tool call)."""
    llm = get_model_llm()
    llm_with_tools = llm.bind_tools(TOOLS)

    step = state["step_count"] + 1
    print(f"\n[Agent - Step {step}] Đang suy nghĩ...")

    response = llm_with_tools.invoke(state["messages"])

    if response.tool_calls:
        for tc in response.tool_calls:
            print(f"  → Action: {tc['name']}({tc['args']})")
    else:
        print(f"  → Thought: Đã đủ thông tin, chuẩn bị trả lời")

    return {**state, "messages": [response], "step_count": step}


def tool_executor_node(state: AgentState) -> AgentState:
    """Thực thi tool calls, thu thập observations."""
    from langchain_core.messages import ToolMessage

    last_message = state["messages"][-1]
    tool_messages = []
    context_parts = []

    for tc in last_message.tool_calls:
        tool_fn = TOOLS_BY_NAME.get(tc["name"])
        if tool_fn:
            try:
                result = tool_fn.invoke(tc["args"])
                print(f"  [Observation] {tc['name']}: {str(result)[:120]}...")
                tool_messages.append(
                    ToolMessage(content=str(result), tool_call_id=tc["id"])
                )
                context_parts.append(f"[{tc['name']}]\n{result}")
            except Exception as e:
                tool_messages.append(
                    ToolMessage(content=f"Lỗi: {e}", tool_call_id=tc["id"])
                )

    new_context = state["retrieved_context"] + "\n\n".join(context_parts)
    return {**state, "messages": tool_messages, "retrieved_context": new_context}


def answer_synthesizer_node(state: AgentState) -> AgentState:
    """Tổng hợp câu trả lời cuối từ context đã thu thập."""
    print(f"\n[Answer Synthesizer] Tổng hợp câu trả lời...")
    llm = get_model_llm()

    synthesis_prompt = f"""Dựa trên thông tin đã truy xuất, hãy trả lời câu hỏi sau một cách đầy đủ và chính xác.
Luôn trích dẫn tên văn bản pháp luật và điều khoản cụ thể.

Câu hỏi: {state['query']}

Thông tin đã truy xuất:
{state['retrieved_context']}

Hãy tổng hợp câu trả lời rõ ràng, có cấu trúc."""

    response = llm.invoke([HumanMessage(content=synthesis_prompt)])
    return {**state, "final_answer": response.content}


# ──────────────────────────────────────────────
# 6. ROUTING LOGIC
# ──────────────────────────────────────────────

def should_continue(state: AgentState) -> str:
    """Quyết định tiếp tục loop hay chuyển sang synthesize."""
    last_message = state["messages"][-1]

    # Nếu LLM không gọi tool nữa → đủ thông tin
    if not getattr(last_message, "tool_calls", None):
        return "synthesize"

    # Nếu vượt max steps → buộc synthesize
    if state["step_count"] >= MAX_STEPS:
        print(f"\n[Guardrail] Đã đạt max_steps={MAX_STEPS}, chuyển sang synthesize")
        return "synthesize"

    return "execute_tools"


# ──────────────────────────────────────────────
# 7. BUILD LANGGRAPH
# ──────────────────────────────────────────────

def build_rag_agent() -> Any:
    graph = StateGraph(AgentState)

    # Add nodes
    graph.add_node("query_analyzer", query_analyzer_node)
    graph.add_node("agent", agent_node)
    graph.add_node("tool_executor", tool_executor_node)
    graph.add_node("answer_synthesizer", answer_synthesizer_node)

    # Entry point
    graph.set_entry_point("query_analyzer")

    # Edges
    graph.add_edge("query_analyzer", "agent")
    graph.add_conditional_edges(
        "agent",
        should_continue,
        {
            "execute_tools": "tool_executor",
            "synthesize": "answer_synthesizer",
        },
    )
    graph.add_edge("tool_executor", "agent")   # loop back
    graph.add_edge("answer_synthesizer", END)

    return graph.compile()


# ──────────────────────────────────────────────
# 8. RUN
# ──────────────────────────────────────────────

def run_query(question: str) -> str:
    agent = build_rag_agent()
    initial_state: AgentState = {
        "messages": [],
        "query": question,
        "step_count": 0,
        "retrieved_context": "",
        "final_answer": "",
    }
    result = agent.invoke(initial_state)
    return result["final_answer"]


# ──────────────────────────────────────────────
# 9. DEMO
# ──────────────────────────────────────────────

if __name__ == "__main__":
    test_questions = [
        "Thuế suất thuế TNDN cho doanh nghiệp FDI tại Việt Nam là bao nhiêu?",
        "Thủ tục đăng ký doanh nghiệp mất bao nhiêu ngày?",
        "Phạt chậm nộp thuế được tính như thế nào?",
    ]

    for i, q in enumerate(test_questions, 1):
        print(f"\n{'#'*60}")
        print(f"# CÂU HỎI {i}")
        print(f"{'#'*60}")
        answer = run_query(q)
        print(f"\n{'─'*60}")
        print(f"[Câu trả lời]\n{answer}")
        print(f"{'─'*60}")