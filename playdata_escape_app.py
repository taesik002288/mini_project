
import os
from dotenv import load_dotenv

import streamlit as st

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory


# ==================================================
# 1. 기본 설정
# ==================================================

st.set_page_config(
    page_title="플레이데이터 탈출😵",
    page_icon="😵",
    layout="wide",
)

load_dotenv()

# session_state는 사용 전에 반드시 초기화
if "openai_api_key" not in st.session_state:
    st.session_state["openai_api_key"] = ""

if "api_key_confirmed" not in st.session_state:
    st.session_state["api_key_confirmed"] = False


# ==================================================
# 2. API Key 입력 화면
# ==================================================

if not st.session_state["api_key_confirmed"]:
    st.title("플레이데이터 탈출😵")
    st.markdown("""
## API Key 입력

게임을 시작하려면 OpenAI API Key가 필요합니다.  
아래 입력창에 API Key를 입력해 주세요.
""")

    api_key_input = st.text_input(
        "OPENAI_API_KEY",
        type="password",
        placeholder="sk-..."
    )

    if api_key_input:
        st.session_state["openai_api_key"] = api_key_input.strip()
        st.session_state["api_key_confirmed"] = True
        os.environ["OPENAI_API_KEY"] = st.session_state["openai_api_key"]
        st.rerun()

    st.stop()


# API Key 확인 이후에만 환경변수 등록
os.environ["OPENAI_API_KEY"] = st.session_state["openai_api_key"]


# ==================================================
# 3. LLM / Parser
# source 기반 LangChain 코드 구조
# ==================================================

MODEL = "gpt-4.1-mini"

model = ChatOpenAI(
    model=MODEL,
    timeout=60,
    max_retries=3,
)

parser = StrOutputParser()


# ==================================================
# 3. 방 데이터
# 공간 순서: 강의실 → 화장실 → 상담실 → 사무실 → 로비
# ==================================================

rooms = [
    {
        "name": "강의실",
        "description": """
강의실에는 빔프로젝터가 켜져 있다.

화이트보드에는 다음 문장이 적혀 있다.

“모든 단어를 똑같이 보지 마라. 중요한 단어에 더 집중하라.”

책상 위에는 Query, Key, Value 카드가 놓여 있다.
""",
        "password": "ATTENTION",
        "objects": {
            "화이트보드": "화이트보드에는 '중요한 단어에 더 집중하라'라고 적혀 있다.",
            "카드": "카드에는 Query, Key, Value가 적혀 있다.",
            "프로젝터": "프로젝터에서 뉴진스의 Attention 뮤직비디오가 재생된다.",
        },
    },
    {
        "name": "화장실",
        "description": """
화장실 거울이 전광판처럼 빛난다.

거울에는 두 문장이 비교되어 있다.

“서울 여행 추천해 줘.”

“3월에 30대 여자 1인 여행자를 위한 3박 4일 서울 여행 코스를 추천해 줘.”

거울 아래에는 다음 문장이 보인다.

“조건이 구체적일수록 결과가 달라진다.”
""",
        "password": "PROMPT",
        "objects": {
            "거울": "거울이 말한다. '질문이 모호하면 답변도 모호해진다.'",
            "메모": "메모에는 'AI에게 건네는 질문이나 지시'라고 쓰여 있다.",
            "세면대": "세수나 한번 하고 가시죠",
        },
    },
    {
        "name": "상담실",
        "description": """
상담실에는 노트북과 상담 기록지가 놓여 있다.

노트북 화면에는 다음 흐름이 보인다.

입력 → 프롬프트 → 모델 → 파서 → 결과

책상 위 키링에는 다음 문장이 새겨져 있다.

prompt | model | parser
""",
        "password": "CHAIN",
        "objects": {
            "노트북": "노트북에는 '입력 → 프롬프트 → 모델 → 파서 → 결과' 흐름이 표시되어 있다.",
            "기록지": "기록지에는 'LLM 앱은 여러 단계를 하나의 흐름으로 연결한다'라고 적혀 있다.",
            "키링": "키링에는 'prompt | model | parser'라고 적혀 있다.",
        },
    },
    {
        "name": "사무실",
        "description": """
사무실 중앙에는 매니저님의 노트북이 켜져 있다.

화면에는 대화 기록이 남아 있다.

session_id: playdata_escape_01

- 사용자: 내 이름은 엔코아야.
- AI: 기억해 둘게. 엔코아님.
- 사용자: 내 이름이 뭐였지?
- AI: 엔코아님입니다.

화이트보드에는 다음 문장이 적혀 있다.

“대화형 AI가 이전 대화를 기억하려면 기록을 저장하고 다시 불러와야 한다.”

출입 카드에는 다음 빈칸이 보인다.

M _ M _ R _
""",
        "password": "MEMORY",
        "objects": {
            "노트북": "노트북에는 session_id와 이전 대화 기록이 저장되어 있다.",
            "화이트보드": "화이트보드에는 'AI가 이전 대화를 기억하려면 기록이 필요하다'라고 적혀 있다.",
            "카드": "출입 카드에는 M _ M _ R _ 라는 빈칸이 있다.",
        },
    },
    {
        "name": "플레이데이터 로비",
        "description": """
플레이데이터 로비의 조명이 깜빡인다.

출입문에는 다음 문구가 붙어 있다.

“문장을 작은 조각으로 나누면 길이 보인다.”

그 아래에는 종이 조각이 붙어 있다.

K / E / T / N / O

안내 데스크 위에는 A4용지가 놓여 있다.
""",
        "password": "TOKEN",
        "objects": {
            "출입문": "출입문 화면에는 'AI는 문장을 작은 단위로 나누어 처리한다'라고 적혀 있다.",
            "종이": "종이 조각에는 K / E / T / N / O 알파벳이 적혀 있다. 순서를 바꾸면 하나의 개념이 된다.",
            "A4용지": "A4용지에는 '문장을 작은 단위로 나누는 과정'이라고 적혀 있다.",
        },
    },
]


# ==================================================
# 4. 상태 초기화
# ==================================================

def make_intro_message():
    return """
# 플레이데이터 탈출😵

system: 밤 9시 58분, 갑작스럽게 플레이데이터 교육장의 자동문이 잠겼다.

system: 교육장을 관리하는 AI 매니저봇이 깨어났다.

[매니저봇: "복습을 하지 않을 경우 퇴실 체크가 불가합니다 🥹."]

system: 복습을 하시겠습니까?
"""


def init_game_state():
    if "mode" not in st.session_state:
        st.session_state.mode = "intro"

    if "room_index" not in st.session_state:
        st.session_state.room_index = 0

    if "messages" not in st.session_state:
        st.session_state.messages = []

    if "wrong_count" not in st.session_state:
        st.session_state.wrong_count = 0

    if "hint_count" not in st.session_state:
        st.session_state.hint_count = 0

    if "cleared_rooms" not in st.session_state:
        st.session_state.cleared_rooms = []

    if "checked_items" not in st.session_state:
        st.session_state.checked_items = {}

    if "waiting_hint_choice" not in st.session_state:
        st.session_state.waiting_hint_choice = False

    if "game_over" not in st.session_state:
        st.session_state.game_over = False

    if "escaped" not in st.session_state:
        st.session_state.escaped = False

    if "session_store" not in st.session_state:
        st.session_state.session_store = {}

    if "started" not in st.session_state:
        st.session_state.started = True
        st.session_state.messages.append({
            "role": "assistant",
            "content": make_intro_message()
        })


# ==================================================
# 5. LangChain 메모리
# source 기반 코드 구조
# ==================================================

def get_session_history(session_id: str) -> InMemoryChatMessageHistory:
    if session_id not in st.session_state.session_store:
        st.session_state.session_store[session_id] = InMemoryChatMessageHistory()

    return st.session_state.session_store[session_id]


# ==================================================
# 6. LangChain Prompt / Chain
# source 기반 코드 구조
# ==================================================

game_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """
너는 '플레이데이터 탈출😵'이라는 AI 방탈출 게임의 진행자다.

너의 역할:
- 사용자의 행동 결과를 게임 진행자처럼 자연스럽게 설명한다.
- 모든 응답은 한국어로 한다.
- 너무 길게 말하지 않는다.
- event_result를 바탕으로만 말한다.
- 사용자가 정답을 맞히기 전에는 암호를 먼저 알려주지 않는다.
- event_result에 GAME OVER가 있으면 게임오버 분위기로 말한다.
- event_result에 탈출 성공이 있으면 엔딩 분위기로 말한다.

현재 방: {room_name}
현재 방 설명: {room_description}
이벤트 결과: {event_result}
"""
    ),
    MessagesPlaceholder(variable_name="history"),
    ("human", "{input}"),
])

base_game_chain = game_prompt | model | parser

chat_game = RunnableWithMessageHistory(
    base_game_chain,
    get_session_history,
    input_messages_key="input",
    history_messages_key="history",
)


# ==================================================
# 7. 유틸 함수
# ==================================================

def get_current_room():
    return rooms[st.session_state.room_index]


def normalize_text(text):
    return text.strip().replace(" ", "").upper()


def get_checked_items(room_name):
    if room_name not in st.session_state.checked_items:
        st.session_state.checked_items[room_name] = []

    return st.session_state.checked_items[room_name]


def add_checked_item(room_name, item_name):
    checked_items = get_checked_items(room_name)

    if item_name not in checked_items:
        checked_items.append(item_name)


def get_room_status(room):
    room_name = room["name"]
    object_names = ", ".join(room["objects"].keys())
    checked_items = get_checked_items(room_name)

    if checked_items:
        checked_text = ", ".join(checked_items)
    else:
        checked_text = "아직 확인한 항목이 없습니다."

    return f"""
## 현재 공간: {room_name}

{room["description"]}

확인할 수 있는 항목:
{object_names}

확인한 항목:
{checked_text}
"""


def get_ending_grade():
    hint_count = st.session_state.hint_count
    wrong_count = st.session_state.wrong_count

    if hint_count == 0 and wrong_count <= 2:
        return "S급 엔딩: AI 마스터 탈출자"
    elif hint_count <= 1 and wrong_count <= 4:
        return "A급 엔딩: 우수 수강생 탈출자"
    elif wrong_count <= 7:
        return "B급 엔딩: 복습 필요 탈출자"
    else:
        return "C급 엔딩: 가까스로 탈출"


def classify_review_answer(user_text):
    text = normalize_text(user_text)

    negative_words = [
        "아니", "싫어", "싫", "안해", "안함", "안할래",
        "못해", "몰라", "나갈래", "NO", "N"
    ]

    positive_words = [
        "네", "응", "좋아", "좋습니다", "할게", "하겠습니다",
        "복습", "시작", "해야죠", "YES", "Y"
    ]

    for word in negative_words:
        if word in text:
            return "negative"

    for word in positive_words:
        if word in text:
            return "positive"

    return "neutral"


def ask_llm(user_input, event_result):
    current_room = get_current_room()

    config = {
        "configurable": {
            "session_id": "playdata_escape_session"
        }
    }

    try:
        return chat_game.invoke(
            {
                "input": user_input,
                "room_name": current_room["name"],
                "room_description": current_room["description"],
                "event_result": event_result,
            },
            config=config,
        )

    except Exception as e:
        return f"""
system: LLM 호출 중 오류가 발생했습니다.

오류 내용:
{e}

아래는 게임 로직상 처리된 결과입니다.

{event_result}
"""


def reset_game():
    for key in list(st.session_state.keys()):
        del st.session_state[key]


# ==================================================
# 8. 게임 이벤트 처리
# ==================================================

def process_intro_input(user_input):
    sentiment = classify_review_answer(user_input)

    if sentiment == "positive":
        st.session_state.mode = "game"

        first_room = get_current_room()

        return f"""
system: 매니저봇이 고개를 끄덕였다.

[매니저봇: "좋습니다. 첫 번째 복습 공간으로 이동합니다."]

{get_room_status(first_room)}
"""

    if sentiment == "negative":
        st.session_state.game_over = True

        return """
system: 매니저봇의 표정이 차갑게 굳었다.

[매니저봇: "복습을 거부하셨습니다."]

system: 당신은 주말 동안 플레이데이터에 갇혔습니다.

GAME OVER
"""

    return """
system: 복습 여부를 더 명확하게 입력해야 한다.

예시:
- 네
- 복습할게요
- 아니요
"""


def handle_hint_choice(user_input):
    normalized = normalize_text(user_input)

    if normalized in [
        "그냥한다",
        "그냥",
        "안본다",
        "힌트안본다",
        "안볼래",
        "괜찮아"
    ]:
        st.session_state.waiting_hint_choice = False

        return """
system: 당신은 힌트를 보지 않고 다시 도전하기로 했다.

system: 강사님이 조용히 고개를 끄덕인다.
"""

    if normalized in [
        "네"
        "힌트확인",
        "힌트 확인"
        "힌트를확인한다",
        "힌트확인한다",
        "확인",
        "확인한다"
    ]:
        st.session_state.waiting_hint_choice = False
        st.session_state.game_over = True

        return """
system: 매니저님의 화난 얼굴이 보인다.

[매니저님: "이것도 모르시면 더 공부하다 가셔야죠."]

system: 당신은 주말 동안 플레이데이터에 갇히게 되었다.

GAME OVER
"""

    return """
system: 정확히 입력하세요.

선택지: "그냥 한다" or "힌트 확인"
"""


def process_game_input(user_input):
    if st.session_state.game_over:
        return "이미 게임오버입니다. 다시 시작하려면 '초기화'라고 입력하세요."

    if st.session_state.escaped:
        return "이미 플레이데이터 탈출에 성공했습니다. 다시 시작하려면 '초기화'라고 입력하세요."

    if st.session_state.waiting_hint_choice:
        return handle_hint_choice(user_input)

    current_room = get_current_room()
    room_name = current_room["name"]
    user_text = user_input.strip()
    normalized = normalize_text(user_text)

    # 힌트 요청
    if normalized == "힌트":
        st.session_state.hint_count += 1
        st.session_state.waiting_hint_choice = True

        return """
system: 강사님의 슬픈 표정이 보인다.

[강사님: "수업 시간에 다 배운 건데..."]

system: 그래도 힌트를 확인하시겠습니까?
"""

    # 현재 공간 설명
    if "둘러" in user_text or "설명" in user_text or "현재" in user_text:
        return get_room_status(current_room)

    # 항목 확인
    for object_name, clue in current_room["objects"].items():
        if object_name in user_text:
            add_checked_item(room_name, object_name)
            checked_items = ", ".join(get_checked_items(room_name))

            return f"""
{object_name}을/를 확인했습니다.

{clue}

확인한 항목:
{checked_items}
"""

    # 암호 입력
    candidate = user_text

    if user_text.startswith("암호"):
        candidate = user_text.replace("암호", "", 1).strip()

    # 정답은 대소문자 구별 X
    if normalize_text(candidate) == normalize_text(current_room["password"]):
        if room_name not in st.session_state.cleared_rooms:
            st.session_state.cleared_rooms.append(room_name)

        # 마지막 공간인 로비까지 통과한 경우
        if st.session_state.room_index == len(rooms) - 1:
            st.session_state.escaped = True
            grade = get_ending_grade()

            return f"""
정답입니다.

마지막 출입문이 열립니다.

system: 플레이데이터의 자동문이 열렸다.

system: 차가운 밤공기가 들어온다.

축하합니다. 플레이데이터 탈출 성공!

엔딩 등급: {grade}

힌트 사용 횟수: {st.session_state.hint_count}
오답 횟수: {st.session_state.wrong_count}
"""

        # 다음 공간 이동
        st.session_state.room_index += 1
        next_room = get_current_room()

        return f"""
정답입니다.

{room_name}의 문이 열렸습니다.

다음 공간으로 이동합니다.

{get_room_status(next_room)}
"""

    # 암호라고 입력했는데 틀린 경우
    if user_text.startswith("암호"):
        st.session_state.wrong_count += 1

        return f"""
암호가 틀렸습니다.

현재 공간의 단서를 다시 확인해 보세요.

오답 횟수: {st.session_state.wrong_count}
"""

    return """
system:
그 행동으로는 특별한 단서를 찾지 못했습니다.

확인할 수 있는 항목을 조사하거나 암호를 입력해 보세요.
"""


def process_user_input(user_input):
    normalized = normalize_text(user_input)

    if normalized in ["초기화", "다시시작", "RESET"]:
        reset_game()
        st.rerun()

    if st.session_state.mode == "intro":
        return process_intro_input(user_input)

    return process_game_input(user_input)


# ==================================================
# 9. Streamlit 화면
# 채팅 누적형 / 버튼 없음
# ==================================================

init_game_state()

st.caption("AI가 진행하는 LangChain 기반 방탈출 게임")

with st.sidebar:
    st.header("게임 상태")

    if st.session_state.game_over:
        st.error("GAME OVER")
    elif st.session_state.escaped:
        st.success("탈출 성공")
    elif st.session_state.mode == "intro":
        st.write("현재 상태: **복습 여부 확인 중**")
    else:
        current_room = get_current_room()
        st.write(f"현재 공간: **{current_room['name']}**")
        st.write(f"진행도: **{st.session_state.room_index + 1} / {len(rooms)}**")

    st.write(f"힌트 사용 횟수: **{st.session_state.hint_count}**")
    st.write(f"오답 횟수: **{st.session_state.wrong_count}**")

    st.divider()

    st.subheader("통과한 공간")

    if st.session_state.cleared_rooms:
        for room_name in st.session_state.cleared_rooms:
            st.write(f"✅ {room_name}")
    else:
        st.write("아직 통과한 공간이 없습니다.")

    st.divider()
    st.write("정답은 영어로 채팅창에 입력해주세요. 대소문자 구분X 예) Home")
    st.write("다시 시작: 채팅창에 **초기화** 입력")


for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])


user_input = st.chat_input(
    "입력하세요. 예: 화이트보드 확인 / 힌트 / 정답 입력 / 초기화\n정답은 영어로 입력해야 합니다(대소문자 구분X)"
)

if user_input:
    st.session_state.messages.append({
        "role": "user",
        "content": user_input
    })

    event_result = process_user_input(user_input)

    if event_result.startswith("LLM_GUIDE::"):
        event_result_for_llm = event_result.replace("LLM_GUIDE::", "", 1).strip()
        assistant_response = ask_llm(user_input, event_result_for_llm)
    else:
        assistant_response = event_result

    st.session_state.messages.append({
        "role": "assistant",
        "content": assistant_response
    })

    st.rerun() 
