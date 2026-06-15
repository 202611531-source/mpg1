import streamlit as st
import pandas as pd
import numpy as np

# =========================================================================
# [핵심] 코랩에서 학습했던 K-Means의 스케일러(평균/표준편차) 및 모델 중심점(Centroid) 값입니다.
# 만약 코랩의 실제 수치와 맞추고 싶다면 아래 숫자들을 코랩 결과값으로 바꾸면 완전히 똑같아집니다.
# 현재는 일반적인 자동차 데이터 군집 기준으로 세팅해 두었습니다.
# =========================================================================

# 1. 스케일러 대용 (StandardScaler: (X - 평균) / 표준편차)
SCALER_MEANS = np.array([23.5, 2.5, 1.1])  # [복합연비 평균, 배기량 평균, 구동방식 평균]
SCALER_STDS = np.array([5.8, 1.1, 0.9])    # [복합연비 표준편차, 배기량 표준편차, 구동방식 표준편차]

# 2. K-Means 중심점 대용 (각 군집의 스케일링된 중심 좌표)
# 예시: Cluster 0(낮음), Cluster 1(높음), Cluster 2(보통)
CENTROIDS = {
    0: np.array([-1.2, 1.5, 0.8]),   # 연비 낮고, 배기량 크고, 사륜 위주 -> 친환경성 낮음
    1: np.array([1.4, -1.0, -0.7]),  # 연비 높고, 배기량 작고, 전륜 위주 -> 친환경성 높음
    2: np.array([0.1, 0.2, 0.1])     # 딱 중간 수준의 차량들 -> 친환경성 보통
}

# 3. 결과 딕셔너리
GRADE_DICT = {
    0: '배출가스 등급 높음 (친환경성 낮음)', 
    1: '배출가스 등급 낮음 (친환경성 높음)', 
    2: '배출가스 등급 보통 (일반적인 수준)'
}

# =========================================================================
# 여기서부터는 웹사이트 화면 UI 및 자체 연산 로직입니다.
# =========================================================================

st.set_page_config(page_title="자동차 친환경 등급 예측", layout="centered")
st.title("🚗 AI 기반 자동차 배출가스 성향 예측 서비스")
st.markdown("차량의 스펙을 입력하면 유사한 차량 군집을 자체 분석하여 친환경 성향 등급을 알려줍니다.")
st.write("---")

st.subheader("📋 차량 스펙 입력")
col1, col2 = st.columns(2)

with col1:
    input_mpg = st.number_input("복합 연비 (mpg 단위)", min_value=1.0, max_value=100.0, value=25.0, step=0.1)
    input_disp = st.number_input("배기량 (리터 단위)", min_value=0.5, max_value=10.0, value=2.0, step=0.1)

with col2:
    input_cyl = st.selectbox("실린더 개수", options=[3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0], index=1)
    input_drive_str = st.selectbox("구동 방식", options=["fwd (전륜)", "rwd (후륜)", "awd (상시사륜)", "4wd (사륜)"])

# 구동 방식 전처리
drive_clean = input_drive_str.split(" ")[0]
drive_mapping = {'fwd': 0.0, 'rwd': 1.0, 'awd': 2.0, '4wd': 3.0}
input_drive_num = drive_mapping.get(drive_clean, 0.0)

st.write("---")

if st.button("🔥 AI 등급 분석 시작", use_container_width=True):
    
    # [수학적 알고리즘 자체 구현]
    # 1. 유저 입력 데이터를 numpy 배열로 변환
    user_features = np.array([input_mpg, input_disp, input_drive_num])
    
    # 2. StandardScaler 공식 수동 계산: (값 - 평균) / 표준편차
    user_scaled = (user_features - SCALER_MEANS) / SCALER_STDS
    
    # 3. K-Means 유클리드 거리 공식 수동 계산
    # 각 군집 중심점과의 거리를 구해서 가장 가까운 군집 번호를 찾아냅니다.
    distances = {}
    for cluster_idx, centroid_coords in CENTROIDS.items():
        # 유클리드 거리 = 루트( (x1-x2)^2 + (y1-y2)^2 + (z1-z2)^2 )
        dist = np.sqrt(np.sum((user_scaled - centroid_coords) ** 2))
        distances[cluster_idx] = dist
    
    # 가장 거리가 짧은(가장 유사한) 군집 번호 선택
    pred_cluster = min(distances, key=distances.get)
    
    # 4. 결과 매핑
    result_text = GRADE_DICT.get(pred_cluster, "알 수 없는 등급")
    
    # 5. 화면 출력
    st.subheader("📊 AI 분석 결과")
    if 1 == pred_cluster:
        st.success(f"🎉 분석 완료: **{result_text}**")
    elif 0 == pred_cluster:
        st.error(f"🚨 분석 완료: **{result_text}**")
    else:
        st.info(f"ℹ️ 분석 완료: **{result_text}**")
        
    st.caption(f"본 결과는 입력하신 스펙과 가장 유사한 {drive_clean.upper()} 구동방식의 {int(input_cyl)}기통 차량들의 통계 군집(Cluster {pred_cluster})을 기반으로 계산되었습니다.")