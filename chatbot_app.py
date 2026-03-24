import streamlit as st
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import anthropic
import json

# ── 페이지 설정 ──────────────────────────────────────────────
st.set_page_config(
    page_title="🎢 롤러코스터 물리 시뮬레이터",
    page_icon="🎢",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS 스타일 ────────────────────────────────────────────────
st.markdown("""
<style>
    .main-title {
        text-align: center;
        font-size: 2.5rem;
        font-weight: bold;
        color: #FF6B6B;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.1);
        padding: 1rem 0;
    }
    .subtitle {
        text-align: center;
        font-size: 1.1rem;
        color: #666;
        margin-bottom: 2rem;
    }
    .energy-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1rem;
        border-radius: 10px;
        color: white;
        text-align: center;
        margin: 0.5rem 0;
    }
    .pe-card {
        background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
        padding: 1rem;
        border-radius: 10px;
        color: white;
        text-align: center;
        margin: 0.5rem 0;
    }
    .ke-card {
        background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%);
        padding: 1rem;
        border-radius: 10px;
        color: white;
        text-align: center;
        margin: 0.5rem 0;
    }
    .total-card {
        background: linear-gradient(135deg, #43e97b 0%, #38f9d7 100%);
        padding: 1rem;
        border-radius: 10px;
        color: white;
        text-align: center;
        margin: 0.5rem 0;
    }
    .info-box {
        background: #f0f7ff;
        border-left: 4px solid #4facfe;
        padding: 1rem;
        border-radius: 0 8px 8px 0;
        margin: 1rem 0;
    }
    .warning-box {
        background: #fff3e0;
        border-left: 4px solid #ff9800;
        padding: 1rem;
        border-radius: 0 8px 8px 0;
        margin: 1rem 0;
    }
    .chat-container {
        border: 2px solid #e0e0e0;
        border-radius: 15px;
        padding: 1rem;
        background: #fafafa;
        min-height: 200px;
        max-height: 400px;
        overflow-y: auto;
    }
    .stButton > button {
        border-radius: 20px;
        font-weight: bold;
        transition: all 0.3s ease;
    }
    .metric-value {
        font-size: 1.8rem;
        font-weight: bold;
    }
    .formula-box {
        background: #f8f9fa;
        border: 1px solid #dee2e6;
        border-radius: 8px;
        padding: 1rem;
        font-family: monospace;
        text-align: center;
        font-size: 1.1rem;
        color: #333;
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)

# ── 상수 정의 ──────────────────────────────────────────────────
G = 9.8  # 중력가속도 (m/s²)
MASS_DEFAULT = 60  # 기본 질량 (kg)

# ── 물리 계산 함수 ─────────────────────────────────────────────
def calc_potential_energy(mass, height):
    """위치에너지 계산 (J)"""
    return mass * G * height

def calc_kinetic_energy(mass, velocity):
    """운동에너지 계산 (J)"""
    return 0.5 * mass * velocity ** 2

def calc_velocity_from_height(h_start, h_current):
    """에너지 보존 법칙으로 속도 계산"""
    delta_h = h_start - h_current
    if delta_h < 0:
        return 0.0
    return np.sqrt(2 * G * delta_h)

def generate_rollercoaster_track(points):
    """
    points: [(x, h), ...] 형태의 좌표 리스트
    부드러운 곡선으로 보간
    """
    if len(points) < 2:
        return np.array([0]), np.array([0])
    
    xs = np.array([p[0] for p in points])
    hs = np.array([p[1] for p in points])
    
    # 선형 보간 후 부드럽게 처리
    x_fine = np.linspace(xs[0], xs[-1], 500)
    h_fine = np.interp(x_fine, xs, hs)
    
    # 가우시안 스무딩
    from scipy.ndimage import gaussian_filter1d
    h_smooth = gaussian_filter1d(h_fine, sigma=8)
    
    return x_fine, h_smooth

def check_physics_validity(start_height, track_heights):
    """물리적 가능 여부 확인 (에너지 부족 지점 탐지)"""
    invalid_points = []
    for i, h in enumerate(track_heights):
        if h > start_height:
            invalid_points.append(i)
    return invalid_points

# ── 플롯 생성 함수 ─────────────────────────────────────────────
def create_track_plot(x_track, h_track, mass, car_position_idx=None):
    """롤러코스터 트랙 시각화"""
    h_start = h_track[0]
    
    # 에너지 계산
    pe_values = [calc_potential_energy(mass, h) for h in h_track]
    ke_values = []
    v_values = []
    
    for h in h_track:
        v = calc_velocity_from_height(h_start, h)
        v_values.append(v)
        ke_values.append(calc_kinetic_energy(mass, v))
    
    total_energy = pe_values[0]  # 최초 에너지
    
    fig = make_subplots(
        rows=3, cols=1,
        subplot_titles=(
            "🎢 롤러코스터 트랙",
            "⚡ 에너지 변화 그래프",
            "🚀 속도 변화 그래프"
        ),
        vertical_spacing=0.12,
        row_heights=[0.45, 0.3, 0.25]
    )
    
    # ── 트랙 그리기 ──
    # 지면
    fig.add_trace(
        go.Scatter(
            x=[x_track[0], x_track[-1]],
            y=[0, 0],
            mode='lines',
            line=dict(color='#8B4513', width=3),
            name='지면',
            showlegend=False
        ), row=1, col=1
    )
    
    # 트랙 아래 채우기
    fig.add_trace(
        go.Scatter(
            x=np.concatenate([x_track, x_track[::-1]]),
            y=np.concatenate([h_track, np.zeros(len(h_track))]),
            fill='toself',
            fillcolor='rgba(144, 238, 144, 0.3)',
            line=dict(color='rgba(0,0,0,0)'),
            name='높이',
            showlegend=False
        ), row=1, col=1
    )
    
    # 물리 불가 구간 표시
    invalid_mask = np.array(h_track) > h_start
    if any(invalid_mask):
        invalid_x = x_track[invalid_mask]
        invalid_h = np.array(h_track)[invalid_mask]
        fig.add_trace(
            go.Scatter(
                x=invalid_x, y=invalid_h,
                mode='markers',
                marker=dict(color='red', size=4, symbol='x'),
                name='⚠️ 에너지 부족 구간',
            ), row=1, col=1
        )
    
    # 트랙 라인
    fig.add_trace(
        go.Scatter(
            x=x_track, y=h_track,
            mode='lines',
            line=dict(color='#2E4057', width=4),
            name='트랙',
        ), row=1, col=1
    )
    
    # 롤러코스터 카트
    if car_position_idx is not None:
        car_idx = min(car_position_idx, len(x_track) - 1)
        car_x = x_track[car_idx]
        car_h = h_track[car_idx]
        car_v = v_values[car_idx]
        car_pe = pe_values[car_idx]
        car_ke = ke_values[car_idx]
        
        fig.add_trace(
            go.Scatter(
                x=[car_x], y=[car_h + 1.5],
                mode='markers+text',
                marker=dict(
                    color='#FF6B6B',
                    size=25,
                    symbol='square',
                    line=dict(color='#333', width=2)
                ),
                text=['🎢'],
                textposition='middle center',
                name='카트',
                hovertemplate=(
                    f"위치: {car_x:.1f}m<br>"
                    f"높이: {car_h:.1f}m<br>"
                    f"속도: {car_v:.2f}m/s<br>"
                    f"위치에너지: {car_pe:.0f}J<br>"
                    f"운동에너지: {car_ke:.0f}J"
                )
            ), row=1, col=1
        )
        
        # 현재 높이 표시선
        fig.add_trace(
            go.Scatter(
                x=[car_x, car_x], y=[0, car_h],
                mode='lines',
                line=dict(color='#FF6B6B', width=2, dash='dot'),
                showlegend=False
            ), row=1, col=1
        )
    
    # 시작점 표시
    fig.add_trace(
        go.Scatter(
            x=[x_track[0]], y=[h_track[0]],
            mode='markers+text',
            marker=dict(color='gold', size=15, symbol='star'),
            text=['START'],
            textposition='top center',
            name='출발점',
            textfont=dict(size=10, color='orange')
        ), row=1, col=1
    )
    
    # 종료점 표시
    fig.add_trace(
        go.Scatter(
            x=[x_track[-1]], y=[h_track[-1]],
            mode='markers+text',
            marker=dict(color='green', size=15, symbol='star'),
            text=['END'],
            textposition='top center',
            name='종료점',
            textfont=dict(size=10, color='green')
        ), row=1, col=1
    )
    
    # ── 에너지 그래프 ──
    fig.add_trace(
        go.Scatter(
            x=x_track, y=pe_values,
            mode='lines',
            line=dict(color='#f5576c', width=2.5),
            fill='tozeroy',
            fillcolor='rgba(245, 87, 108, 0.2)',
            name='위치에너지 (PE)',
        ), row=2, col=1
    )
    
    fig.add_trace(
        go.Scatter(
            x=x_track, y=ke_values,
            mode='lines',
            line=dict(color='#4facfe', width=2.5),
            fill='tozeroy',
            fillcolor='rgba(79, 172, 254, 0.2)',
            name='운동에너지 (KE)',
        ), row=2, col=1
    )
    
    # 역학적 에너지 (보존)
    te_values = [pe + ke for pe, ke in zip(pe_values, ke_values)]
    fig.add_trace(
        go.Scatter(
            x=x_track, y=te_values,
            mode='lines',
            line=dict(color='#43e97b', width=2, dash='dash'),
            name='역학적 에너지 (TE)',
        ), row=2, col=1
    )
    
    # ── 속도 그래프 ──
    fig.add_trace(
        go.Scatter(
            x=x_track, y=v_values,
            mode='lines',
            line=dict(color='#764ba2', width=2.5),
            fill='tozeroy',
            fillcolor='rgba(118, 75, 162, 0.2)',
            name='속도 (m/s)',
        ), row=3, col=1
    )
    
    # 레이아웃
    max_h = max(h_track) if max(h_track) > 0 else 10
    
    fig.update_layout(
        height=800,
        showlegend=True,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1
        ),
        plot_bgcolor='#f8f9fa',
        paper_bgcolor='white',
        font=dict(family="Malgun Gothic, Arial", size=12),
        margin=dict(l=60, r=30, t=80, b=60),
        hovermode='x unified'
    )
    
    fig.update_xaxes(
        title_text="수평 거리 (m)", row=3, col=1,
        gridcolor='#e0e0e0'
    )
    fig.update_yaxes(
        title_text="높이 (m)", row=1, col=1,
        range=[-2, max_h * 1.3],
        gridcolor='#e0e0e0'
    )
    fig.update_yaxes(
        title_text="에너지 (J)", row=2, col=1,
        gridcolor='#e0e0e0'
    )
    fig.update_yaxes(
        title_text="속도 (m/s)", row=3, col=1,
        gridcolor='#e0e0e0'
    )
    
    return fig, v_values, pe_values, ke_values

# ── AI 해설 함수 ─────────────────────────────────────────────
def get_ai_explanation(client, track_info, energy_info, user_question=None):
    """Claude AI 물리 선생님 해설 생성"""
    
    system_prompt = """당신은 중학교 물리 선생님입니다. 
    학생들에게 롤러코스터를 통해 위치에너지와 운동에너지를 친절하고 쉽게 설명해주세요.
    
    설명 원칙:
    1. 중학생 수준에 맞는 쉬운 언어 사용
    2. 실생활 예시와 비유 활용
    3. 핵심 공식을 명확히 제시
    4. 격려하는 긍정적 톤 유지
    5. 이모지를 적절히 사용하여 재미있게 설명
    6. 마크다운 형식으로 구조화하여 답변
    
    핵심 공식:
    - 위치에너지 (PE) = mgh (m:질량, g:9.8m/s², h:높이)
    - 운동에너지 (KE) = ½mv² (m:질량, v:속도)
    - 역학적 에너지 보존: PE + KE = 일정 (마찰 없는 경우)
    """
    
    track_desc = f"""
    현재 롤러코스터 설정:
    - 질량: {energy_info['mass']}kg
    - 시작 높이: {track_info['start_height']}m
    - 최고 높이: {track_info['max_height']}m  
    - 최저 높이: {track_info['min_height']}m
    - 총 길이: {track_info['total_length']}m
    - 최대 속도: {energy_info['max_velocity']:.2f}m/s
    - 초기 위치에너지: {energy_info['initial_pe']:.0f}J
    - 최대 운동에너지: {energy_info['max_ke']:.0f}J
    """
    
    if user_question:
        user_msg = f"""
        {track_desc}
        
        학생 질문: {user_question}
        
        위 롤러코스터 데이터를 바탕으로 학생의 질문에 답해주세요.
        """
    else:
        user_msg = f"""
        {track_desc}
        
        이 롤러코스터의 에너지 변환을 분석하고, 학생들이 이해하기 쉽도록 설명해주세요.
        특히 다음을 포함해주세요:
        1. 에너지 보존 법칙 설명
        2. 가장 빠른/느린 구간과 이유
        3. 흥미로운 물리 현상
        4. 학생들을 위한 핵심 정리
        """
    
    response = client.messages.create(
        model="claude-sonnet-4-5",
        max_tokens=1024,
        system=system_prompt,
        messages=[{"role": "user", "content": user_msg}]
    )
    
    return response.content[0].text

# ── 세션 상태 초기화 ─────────────────────────────────────────
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "track_points" not in st.session_state:
    st.session_state.track_points = [
        (0, 30), (20, 5), (40, 20), (60, 3), (80, 15), (100, 8), (120, 0)
    ]
if "car_position" not in st.session_state:
    st.session_state.car_position = 0
if "simulation_data" not in st.session_state:
    st.session_state.simulation_data = None

# ── 메인 화면 ────────────────────────────────────────────────
st.markdown('<div class="main-title">🎢 롤러코스터 물리 시뮬레이터</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">위치에너지와 운동에너지로 배우는 에너지 보존 법칙</div>', unsafe_allow_html=True)

# ── 사이드바 ──────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ 시뮬레이터 설정")
    
    # API 키 입력
    st.markdown("### 🔑 API 설정")
    api_key = st.text_input(
        "Anthropic API Key",
        type="password",
        placeholder="sk-ant-...",
        help="Anthropic API 키를 입력하세요"
    )
    
    st.markdown("---")
    
    # 질량 설정
    st.markdown("### 👤 카트 설정")
    mass = st.slider(
        "카트 질량 (kg)",
        min_value=10,
        max_value=200,
        value=MASS_DEFAULT,
        step=5,
        help="롤러코스터 카트의 질량을 설정합니다"
    )
    
    st.markdown("---")
    
    # 트랙 포인트 설정
    st.markdown("### 📍 트랙 설계")
    st.markdown("구간별 높이를 설정하여 트랙을 디자인하세요")
    
    num_points = st.slider("구간 수", min_value=3, max_value=8, value=5)
    
    total_length = st.slider(
        "총 트랙 길이 (m)",
        min_value=50, max_value=300, value=120, step=10
    )
    
    st.markdown("**각 구간 높이 설정:**")
    
    new_points = []
    x_spacing = total_length / (num_points - 1)
    
    # 시작점
    h0 = st.slider("🟡 출발점 높이 (m)", 0, 80, 30, key="h0")
    new_points.append((0, h0))
    
    # 중간 구간
    for i in range(1, num_points - 1):
        x_pos = round(x_spacing * i, 1)
        default_h = max(0, 30 - i * 5 + np.random.randint(-5, 5))
        default_h = min(80, default_h)
        h_i = st.slider(
            f"구간 {i} 높이 (x={x_pos}m)",
            0, 80,
            [5, 20, 3, 15, 8, 10][i % 6],
            key=f"h{i}"
        )
        new_points.append((x_pos, h_i))
    
    # 종료점
    h_end = st.slider("🟢 도착점 높이 (m)", 0, 20, 0, key="h_end")
    new_points.append((total_length, h_end))
    
    st.session_state.track_points = new_points
    
    st.markdown("---")
    
    # 카트 위치 (애니메이션 슬라이더)
    st.markdown("### 🎮 카트 위치")
    car_pos_pct = st.slider(
        "트랙 위치 (%)",
        min_value=0, max_value=100, value=0,
        help="슬라이더로 카트 위치를 이동하세요"
    )
    
    st.markdown("---")
    
    # 공식 참고
    st.markdown("### 📐 핵심 공식")
    st.markdown("""
    <div class="formula-box">
        PE = mgh<br>
        KE = ½mv²<br>
        PE + KE = 일정
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("""
    - **m**: 질량 (kg)
    - **g**: 중력가속도 9.8 m/s²
    - **h**: 높이 (m)
    - **v**: 속도 (m/s)
    """)

# ── 메인 컨텐츠 ──────────────────────────────────────────────
# 트랙 생성
x_track, h_track = generate_rollercoaster_track(st.session_state.track_points)
car_idx = int(car_pos_pct / 100 * (len(x_track) - 1))

# 시뮬레이션 실행
fig, v_values, pe_values, ke_values = create_track_plot(
    x_track, h_track, mass, car_idx
)

# 트랙 정보 계산
h_start = h_track[0]
max_h = max(h_track)
min_h = min(h_track)
max_v = max(v_values)
initial_pe = calc_potential_energy(mass, h_start)
max_ke = calc_kinetic_energy(mass, max_v)
current_h = h_track[car_idx]
current_v = v_values[car_idx]
current_pe = pe_values[car_idx]
current_ke = ke_values[car_idx]

# 시뮬레이션 데이터 저장
st.session_state.simulation_data = {
    "track_info": {
        "start_height": h_start,
        "max_height": max_h,
        "min_height": min_h,
        "total_length": total_length,
    },
    "energy_info": {
        "mass": mass,
        "max_velocity": max_v,
        "initial_pe": initial_pe,
        "max_ke": max_ke,
    }
}

# ── 상단 지표 카드 ─────────────────────────────────────────────
st.markdown("### 📊 현재 카트 상태")

col1, col2, col3, col4, col5 = st.columns(5)

with col1:
    st.markdown(f"""
    <div class="energy-card">
        <div>📍 현재 위치</div>
        <div class="metric-value">{x_track[car_idx]:.1f} m</div>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown(f"""
    <div class="pe-card">
        <div>🏔️ 현재 높이</div>
        <div class="metric-value">{current_h:.1f} m</div>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown(f"""
    <div class="ke-card">
        <div>🚀 현재 속도</div>
        <div class="metric-value">{current_v:.2f} m/s</div>
    </div>
    """, unsafe_allow_html=True)

with col4:
    st.markdown(f"""
    <div class="pe-card">
        <div>⬆️ 위치에너지</div>
        <div class="metric-value">{current_pe:.0f} J</div>
    </div>
    """, unsafe_allow_html=True)

with col5:
    st.markdown(f"""
    <div class="ke-card">
        <div>⚡ 운동에너지</div>
        <div class="metric-value">{current_ke:.0f} J</div>
    </div>
    """, unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ── 물리 불가 경고 ─────────────────────────────────────────────
invalid_points = check_physics_validity(h_start, h_track)
if len(invalid_points) > 10:
    st.markdown("""
    <div class="warning-box">
        ⚠️ <strong>물리 법칙 경고!</strong> 
        현재 트랙에 출발점보다 높은 구간이 있어요. 
        에너지가 부족해서 카트가 통과할 수 없습니다! 
        출발점 높이를 높이거나 해당 구간 높이를 낮춰보세요. 🔴 표시된 구간을 확인하세요.
    </div>
    """, unsafe_allow_html=True)

# ── 그래프 출력 ────────────────────────────────────────────────
st.plotly_chart(fig, use_container_width=True)

# ── 에너지 비교 분석 ───────────────────────────────────────────
st.markdown("### 🔬 에너지 분석 요약")

col_a, col_b, col_c = st.columns(3)

with col_a:
    st.markdown(f"""
    <div class="total-card">
        <div>🌟 역학적 에너지 (보존량)</div>
        <div class="metric-value">{initial_pe:.0f} J</div>
        <div style="font-size:0.85rem; margin-top:0.3rem">= mgh_start = {mass}×9.8×{h_start:.1f}</div>
    </div>
    """, unsafe_allow_html=True)

with col_b:
    st.markdown(f"""
    <div class="pe-card">
        <div>🏔️ 최고 높이</div>
        <div class="metric-value">{max_h:.1f} m</div>
        <div style="font-size:0.85rem; margin-top:0.3rem">위치에너지 최대 구간</div>
    </div>
    """, unsafe_allow_html=True)

with col_c:
    st.markdown(f"""
    <div class="ke-card">
        <div>🚀 최대 속도</div>
        <div class="metric-value">{max_v:.2f} m/s</div>
        <div style="font-size:0.85rem; margin-top:0.3rem">최저점에서 발생 ({min_h:.1f}m)</div>
    </div>
    """, unsafe_allow_html=True)

# ── 에너지 비율 파이 차트 ──────────────────────────────────────
st.markdown("### 🥧 현재 위치의 에너지 비율")

if initial_pe > 0:
    pie_col1, pie_col2 = st.columns([1, 2])
    
    with pie_col1:
        pe_ratio = (current_pe / initial_pe) * 100
        ke_ratio = (current_ke / initial_pe) * 100
        
        pie_fig = go.Figure(data=[go.Pie(
            labels=['위치에너지 (PE)', '운동에너지 (KE)'],
            values=[current_pe, current_ke],
            hole=0.4,
            marker=dict(colors=['#f5576c', '#4facfe']),
            textfont=dict(size=14)
        )])
        
        pie_fig.update_layout(
            showlegend=True,
            height=280,
            margin=dict(l=20, r=20, t=30, b=20),
            annotations=[dict(
                text=f'총<br>{initial_pe:.0f}J',
                x=0.5, y=0.5,
                font_size=13,
                showarrow=False
            )]
        )
        
        st.plotly_chart(pie_fig, use_container_width=True)
    
    with pie_col2:
        st.markdown(f"""
        <div class="info-box">
            <strong>📈 현재 에너지 상태 분석</strong><br><br>
            🔴 위치에너지: <strong>{current_pe:.1f} J</strong> ({pe_ratio:.1f}%)<br>
            🔵 운동에너지: <strong>{current_ke:.1f} J</strong> ({ke_ratio:.1f}%)<br>
            🟢 역학적 에너지 합: <strong>{current_pe + current_ke:.1f} J</strong><br>
            <br>
            높이가 낮아질수록 위치에너지 ↓, 운동에너지 ↑<br>
            높이가 높아질수록 위치에너지 ↑, 운동에너지 ↓<br>
            <br>
            <em>PE + KE = 항상 일정 (에너지 보존 법칙!)</em>
        </div>
        """, unsafe_allow_html=True)

# ── AI 물리 선생님 채팅 ────────────────────────────────────────
st.markdown("---")
st.markdown("## 🤖 AI 물리 선생님과 대화하기")

if not api_key:
    st.markdown("""
    <div class="info-box">
        💡 사이드바에서 <strong>Anthropic API Key</strong>를 입력하면 
        AI 물리 선생님과 대화할 수 있어요!<br>
        롤러코스터의 물리 원리, 계산 방법, 궁금한 점을 자유롭게 질문해보세요. 🎓
    </div>
    """, unsafe_allow_html=True)
else:
    try:
        client = anthropic.Anthropic(api_key=api_key)
        
        # 빠른 질문 버튼
        st.markdown("### 💬 빠른 질문")
        quick_q_col1, quick_q_col2, quick_q_col3, quick_q_col4 = st.columns(4)
        
        quick_questions = [
            "이 롤러코스터의 에너지 변환을 설명해줘",
            "가장 빠른 지점은 어디야?",
            "위치에너지 공식을 설명해줘",
            "왜 에너지가 보존되나요?",
        ]
        
        selected_question = None
        
        with quick_q_col1:
            if st.button(f"❓ {quick_questions[0][:10]}...", use_container_width=True):
                selected_question = quick_questions[0]
        with quick_q_col2:
            if st.button(f"⚡ {quick_questions[1]}", use_container_width=True):
                selected_question = quick_questions[1]
        with quick_q_col3:
            if st.button(f"📐 {quick_questions[2][:10]}...", use_container_width=True):
                selected_question = quick_questions[3]
        with quick_q_col4:
            if st.button(f"🔬 {quick_questions[3][:10]}...", use_container_width=True):
                selected_question = quick_questions[3]
        
        # 채팅 기록 표시
        st.markdown("### 💬 대화창")
        
        chat_container = st.container()
        with chat_container:
            for chat in st.session_state.chat_history:
                if chat["role"] == "user":
                    with st.chat_message("user", avatar="👦"):
                        st.write(chat["content"])
                else:
                    with st.chat_message("assistant", avatar="👨‍🏫"):
                        st.markdown(chat["content"])
        
        # 자동 분석 버튼
        col_btn1, col_btn2 = st.columns([1, 5])
        with col_btn1:
            if st.button("🔍 자동 분석", type="primary"):
                selected_question = None
                with st.spinner("물리 선생님이 분석 중입니다... 🤔"):
                    try:
                        response = get_ai_explanation(
                            client,
                            st.session_state.simulation_data["track_info"],
                            st.session_state.simulation_data["energy_info"],
                            user_question=None
                        )
                        st.session_state.chat_history.append({
                            "role": "assistant",
                            "content": response
                        })
                        st.rerun()
                    except Exception as e:
                        st.error(f"오류가 발생했습니다: {e}")
        
        with col_btn2:
            if st.button("🗑️ 대화 초기화"):
                st.session_state.chat_history = []
                st.rerun()
        
        # 선택된 빠른 질문 처리
        if selected_question and st.session_state.simulation_data:
            st.session_state.chat_history.append({
                "role": "user",
                "content": selected_question
            })
            with st.spinner("물리 선생님이 답변 중입니다... 📚"):
                try:
                    response = get_ai_explanation(
                        client,
                        st.session_state.simulation_data["track_info"],
                        st.session_state.simulation_data["energy_info"],
                        user_question=selected_question
                    )
                    st.session_state.chat_history.append({
                        "role": "assistant",
                        "content": response
                    })
                    st.rerun()
                except Exception as e:
                    st.error(f"오류: {e}")
        
        # 사용자 입력
        user_input = st.chat_input(
            "물리 선생님에게 질문하세요! (예: 가장 빠른 지점은 어디인가요?)"
        )
        
        if user_input and st.session_state.simulation_data:
            st.session_state.chat_history.append({
                "role": "user",
                "content": user_input
            })
            
            with st.spinner("물리 선생님이 답변 중입니다... 📚"):
                try:
                    response = get_ai_explanation(
                        client,
                        st.session_state.simulation_data["track_info"],
                        st.session_state.simulation_data["energy_info"],
                        user_question=user_input
                    )
                    st.session_state.chat_history.append({
                        "role": "assistant",
                        "content": response
                    })
                    st.rerun()
                except anthropic.AuthenticationError:
                    st.error("❌ API 키가 올바르지 않습니다. 확인 후 다시 입력해주세요.")
                except anthropic.RateLimitError:
                    st.error("⏳ 요청이 너무 많습니다. 잠시 후 다시 시도해주세요.")
                except Exception as e:
                    st.error(f"오류가 발생했습니다: {str(e)}")
    
    except Exception as e:
        st.error(f"클라이언트 초기화 오류: {e}")

# ── 학습 노트 ────────────────────────────────────────────────
st.markdown("---")
st.markdown("## 📚 오늘의 물리 학습 노트")

with st.expander("📖 에너지 보존 법칙 알아보기", expanded=False):
    col_note1, col_note2 = st.columns(2)
    
    with col_note1:
        st.markdown("""
        ### ⬆️ 위치에너지 (Potential Energy)
        
        **공식:** `PE = mgh`
        
        - **m**: 물체의 질량 (kg)
        - **g**: 중력가속도 (9.8 m/s²)
        - **h**: 기준점으로부터의 높이 (m)
        
        **핵심 개념:**
        - 높이가 높을수록 위치에너지 ↑
        - 질량이 클수록 위치에너지 ↑
        - 롤러코스터 출발점에서 최대!
        
        **예시:**
        - 60kg 카트, 높이 30m
        - PE = 60 × 9.8 × 30 = **17,640 J**
        """)
    
    with col_note2:
        st.markdown("""
        ### ⚡ 운동에너지 (Kinetic Energy)
        
        **공식:** `KE = ½mv²`
        
        - **m**: 물체의 질량 (kg)
        - **v**: 물체의 속도 (m/s)
        
        **핵심 개념:**
        - 속도가 빠를수록 운동에너지 ↑
        - 속도 2배 → 운동에너지 4배!
        - 롤러코스터 최저점에서 최대!
        
        **예시:**
        - 60kg 카트, 속도 24.2m/s
        - KE = ½ × 60 × 24.2² = **17,640 J**
        """)
    
    st.markdown("""
    ### 🌟 에너지 보존 법칙
    > **마찰이 없는 경우: 위치에너지 + 운동에너지 = 항상 일정**
    > 
    > `PE_처음 + KE_처음 = PE_나중 + KE_나중`
    > 
    > 에너지는 다른 형태로 변환될 뿐, 새로 생기거나 사라지지 않습니다! 🔄
    """)

with st.expander("🧮 직접 계산해보기", expanded=False):
    st.markdown("### 나만의 에너지 계산기")
    
    calc_col1, calc_col2 = st.columns(2)
    
    with calc_col1:
        st.markdown("#### 위치에너지 계산")
        c_mass = st.number_input("질량 (kg)", value=60.0, min_value=1.0, key="c_m")
        c_height = st.number_input("높이 (m)", value=10.0, min_value=0.0, key="c_h")
        c_pe = calc_potential_energy(c_mass, c_height)
        st.success(f"**위치에너지 = {c_pe:.1f} J**")
        st.markdown(f"계산: {c_mass} × 9.8 × {c_height} = {c_pe:.1f} J")
    
    with calc_col2:
        st.markdown("#### 운동에너지 계산")
        c_mass2 = st.number_input("질량 (kg)", value=60.0, min_value=1.0, key="c_m2")
        c_velocity = st.number_input("속도 (m/s)", value=10.0, min_value=0.0, key="c_v")
        c_ke = calc_kinetic_energy(c_mass2, c_velocity)
        st.success(f"**운동에너지 = {c_ke:.1f} J**")
        st.markdown(f"계산: ½ × {c_mass2} × {c_velocity}² = {c_ke:.1f} J")

# ── 푸터 ────────────────────────────────────────────────────
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #888; font-size: 0.9rem; padding: 1rem;">
    🎢 롤러코스터 물리 시뮬레이터 | 중학교 물리 교육용 앱<br>
    에너지 보존 법칙 • 위치에너지 • 운동에너지<br>
    <br>
    ⚠️ 본 시뮬레이터는 마찰과 공기저항을 무시한 이상적인 환경을 가정합니다.
</div>
""", unsafe_allow_html=True)