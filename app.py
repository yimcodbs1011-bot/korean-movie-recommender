"""Streamlit 기반 한국어 영화 추천 비교 웹서비스 (TF-IDF · Word2Vec · Sentence-BERT)."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import qrcode
import streamlit as st


ROOT = Path(__file__).resolve().parent
ART_DIR = ROOT / "artifacts"

st.set_page_config(
    page_title="한국어 영화 추천 시스템 비교",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .main-header {
        background: linear-gradient(135deg, #1B365D 0%, #2C5282 100%);
        padding: 1.4rem 1.8rem;
        border-radius: 10px;
        color: #FFFFFF;
        margin-bottom: 1.2rem;
    }
    .main-header h1 {
        color: #FFFFFF;
        font-size: 1.75rem;
        margin: 0 0 0.35rem 0;
        font-weight: 700;
    }
    .main-header p {
        color: #E2E8F0;
        font-size: 0.95rem;
        margin: 0;
    }
    .query-card {
        background-color: #F8FAFC;
        border: 1px solid #CBD5E1;
        border-left: 5px solid #1B365D;
        border-radius: 8px;
        padding: 1.0rem 1.2rem;
        margin-bottom: 1.1rem;
    }
    .rec-card {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 8px;
        padding: 0.85rem 1.0rem;
        margin-bottom: 0.65rem;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
    }
    .rec-card-shared {
        background-color: #EFF6FF;
        border: 1px solid #93C5FD;
        border-left: 4px solid #2563EB;
    }
    .rec-rank {
        font-size: 0.8rem;
        font-weight: 700;
        color: #1B365D;
        margin-bottom: 0.2rem;
    }
    .rec-title {
        font-size: 1.0rem;
        font-weight: 700;
        color: #0F172A;
        margin-bottom: 0.25rem;
    }
    .rec-meta {
        font-size: 0.83rem;
        color: #475569;
        margin-bottom: 0.2rem;
    }
    .rec-match {
        font-size: 0.79rem;
        color: #1D4ED8;
        font-weight: 600;
    }
    .model-col-header {
        background-color: #1B365D;
        color: #FFFFFF;
        padding: 0.6rem 0.9rem;
        border-radius: 7px;
        margin-bottom: 0.75rem;
        font-weight: 700;
        font-size: 0.98rem;
    }
    .model-col-sub {
        font-size: 0.78rem;
        font-weight: 400;
        color: #CBD5E1;
        display: block;
        margin-top: 0.15rem;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


@st.cache_data
def load_artifacts():
    df = pd.read_pickle(ART_DIR / "movies_meta.pkl").reset_index(drop=True)
    tfidf_sim = np.load(ART_DIR / "tfidf_sim.npy")
    w2v_sim = np.load(ART_DIR / "word2vec_sim.npy")
    sbert_sim = np.load(ART_DIR / "sbert_sim.npy")
    return df, tfidf_sim, w2v_sim, sbert_sim


def get_top5_df(
    df: pd.DataFrame,
    sim_matrix: np.ndarray,
    query_idx: int,
) -> pd.DataFrame:
    scores = sim_matrix[query_idx].copy()
    scores[query_idx] = -1.0
    top_indices = np.argsort(scores)[::-1][:5]

    q_genres = {g.strip() for g in str(df.loc[query_idx, "genres_list"]).split(",") if g.strip()}
    q_keywords = {k.strip() for k in str(df.loc[query_idx, "keywords_list"]).split(",") if k.strip()}

    rows = []
    for rank, idx in enumerate(top_indices, start=1):
        r_genres = {g.strip() for g in str(df.loc[idx, "genres_list"]).split(",") if g.strip()}
        r_keywords = {k.strip() for k in str(df.loc[idx, "keywords_list"]).split(",") if k.strip()}
        rows.append(
            {
                "순위": rank,
                "idx": int(idx),
                "제목": str(df.loc[idx, "title"]),
                "장르": str(df.loc[idx, "genres_list"]),
                "키워드": str(df.loc[idx, "keywords_list"]),
                "개봉연도": int(df.loc[idx, "release_year"]),
                "평점": float(df.loc[idx, "vote_average"]),
                "유사도": float(scores[idx]),
                "공통장르": ", ".join(sorted(q_genres & r_genres)) or "없음",
                "공통키워드": ", ".join(sorted(q_keywords & r_keywords)) or "없음",
            }
        )
    return pd.DataFrame(rows)


def generate_qr_bytes(url: str) -> bytes:
    qr = qrcode.QRCode(
        version=None,
        error_correction=qrcode.constants.ERROR_CORRECT_M,
        box_size=8,
        border=3,
    )
    qr.add_data(url)
    qr.make(fit=True)
    img = qr.make_image(fill_color="#1B365D", back_color="white")
    buf = BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def main() -> None:
    df, tfidf_sim, w2v_sim, sbert_sim = load_artifacts()

    st.markdown(
        """
        <div class="main-header">
            <h1>한국어 영화 비정형 텍스트 기반 추천 모델 비교 서비스</h1>
            <p>가상 한국영화 500편의 줄거리·장르·키워드를 학습한 TF-IDF, Word2Vec, Sentence-BERT 모델의 Top-5 추천 결과를 한 화면에서 비교합니다.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # 사이드바: 모델 설명 및 배포 후 QR코드 생성기
    with st.sidebar:
        st.subheader("모델 구성 안내")
        st.markdown(
            """
            - **TF-IDF**: Kiwi 형태소 분석(내용어) + Unigram·Bigram 코사인 유사도
            - **Word2Vec**: Kiwi 형태소 분석 + Skip-gram 학습 및 TF-IDF 가중 평균 임베딩
            - **Sentence-BERT**: 한국어 사전학습 모델(`jhgan/ko-sroberta-multitask`) 문장 임베딩
            """
        )
        st.caption(f"수록 영화 수: {len(df)}편 | 분석 텍스트: overview + genres + keywords")
        st.divider()

        st.subheader("외부 배포 URL QR코드 생성")
        st.caption("Streamlit Cloud 등 외부 배포 완료 후 실제 접속 URL을 입력하면 QR코드를 즉시 생성합니다.")
        deploy_url = st.text_input(
            "배포된 웹서비스 URL 입력",
            value="",
            placeholder="https://example.streamlit.app",
        ).strip()

        if deploy_url:
            if deploy_url.startswith(("http://", "https://")):
                qr_png = generate_qr_bytes(deploy_url)
                st.image(qr_png, caption="웹서비스 접속 QR코드", width=220)
                st.download_button(
                    label="QR코드 PNG 다운로드",
                    data=qr_png,
                    file_name="movie_recommender_qr.png",
                    mime="image/png",
                    width="stretch",
                )
            else:
                st.warning("http:// 또는 https:// 로 시작하는 올바른 URL을 입력해 주세요.")

    # 영화 검색 및 선택 영역
    col_search, col_select = st.columns([1.1, 2.2])
    with col_search:
        search_kw = st.text_input(
            "영화 제목 검색 (부분 일치)",
            value="",
            placeholder="예: 제주, 서울, 비밀, 001...",
        ).strip()

    if search_kw:
        mask = df["title"].str.contains(search_kw, case=False, na=False)
        filtered_df = df[mask]
    else:
        filtered_df = df

    if filtered_df.empty:
        st.warning(f"'{search_kw}'에 해당하는 영화가 없습니다. 검색어를 수정해 주세요.")
        return

    option_indices = filtered_df.index.tolist()
    selected_idx = col_select.selectbox(
        f"추천 기준 영화 선택 (검색 결과 {len(option_indices)}편)",
        options=option_indices,
        format_func=lambda i: f"{df.loc[i, 'title']} ({df.loc[i, 'release_year']} | {df.loc[i, 'genres_list']})",
    )

    # 선택된 영화 상세 정보 카드
    sel = df.loc[selected_idx]
    st.markdown(
        f"""
        <div class="query-card">
            <div style="font-size:1.15rem; font-weight:700; color:#1B365D; margin-bottom:0.35rem;">
                선택 영화: {sel['title']}
            </div>
            <div style="font-size:0.88rem; color:#334155; margin-bottom:0.4rem;">
                <strong>개봉일:</strong> {sel['release_date']} &nbsp;|&nbsp;
                <strong>상영시간:</strong> {int(sel['runtime'])}분 &nbsp;|&nbsp;
                <strong>평균 평점:</strong> {sel['vote_average']:.1f} (참여 {int(sel['vote_count']):,}명) &nbsp;|&nbsp;
                <strong>장르:</strong> {sel['genres_list']}
            </div>
            <div style="font-size:0.86rem; color:#334155; margin-bottom:0.4rem;">
                <strong>핵심 키워드:</strong> {sel['keywords_list']}
            </div>
            <div style="font-size:0.9rem; color:#1E293B; line-height:1.45;">
                <strong>줄거리:</strong> {sel['overview_clean']}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # 세 모델 Top-5 산출
    res_tfidf = get_top5_df(df, tfidf_sim, selected_idx)
    res_w2v = get_top5_df(df, w2v_sim, selected_idx)
    res_sbert = get_top5_df(df, sbert_sim, selected_idx)

    # 모델 간 중복 추천 횟수 계산
    title_counts: dict[str, int] = {}
    for rdf in (res_tfidf, res_w2v, res_sbert):
        for t in rdf["제목"]:
            title_counts[t] = title_counts.get(t, 0) + 1

    # 3단 병렬 추천 결과 렌더링
    st.subheader("모델별 유사 영화 Top-5 비교")
    model_panels = [
        ("TF-IDF 추천 결과", "Kiwi 형태소 + Unigram·Bigram", res_tfidf),
        ("Word2Vec 추천 결과", "Skip-gram + TF-IDF 가중평균", res_w2v),
        ("Sentence-BERT 추천 결과", "jhgan/ko-sroberta-multitask", res_sbert),
    ]

    cols = st.columns(3, gap="medium")
    for col, (m_title, m_sub, m_df) in zip(cols, model_panels):
        with col:
            st.markdown(
                f"""
                <div class="model-col-header">
                    {m_title}
                    <span class="model-col-sub">{m_sub}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
            for _, row in m_df.iterrows():
                shared_cnt = title_counts.get(row["제목"], 1)
                card_cls = "rec-card rec-card-shared" if shared_cnt >= 2 else "rec-card"
                badge = f" · {shared_cnt}개 모델 공통" if shared_cnt >= 2 else ""
                st.markdown(
                    f"""
                    <div class="{card_cls}">
                        <div class="rec-rank">{int(row['순위'])}위 · 유사도 {row['유사도']:.4f}{badge}</div>
                        <div class="rec-title">{row['제목']}</div>
                        <div class="rec-meta">장르: {row['장르']} | 개봉: {row['개봉연도']} | 평점: {row['평점']:.1f}</div>
                        <div class="rec-meta">키워드: {row['키워드']}</div>
                        <div class="rec-match">공통 장르: {row['공통장르']} / 공통 키워드: {row['공통키워드']}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    # 교차 비교 요약 및 차트
    st.divider()
    st.subheader("추천 결과 교차 분석 및 유사도 비교")

    c_left, c_right = st.columns([1.3, 1.0])
    with c_left:
        fig = go.Figure()
        ranks = [f"{r}위" for r in range(1, 6)]
        fig.add_trace(go.Bar(name="TF-IDF", x=ranks, y=res_tfidf["유사도"], marker_color="#1B365D"))
        fig.add_trace(go.Bar(name="Word2Vec", x=ranks, y=res_w2v["유사도"], marker_color="#2B6CB0"))
        fig.add_trace(go.Bar(name="Sentence-BERT", x=ranks, y=res_sbert["유사도"], marker_color="#63B3ED"))
        fig.update_layout(
            barmode="group",
            title="순위별 코사인 유사도 점수 비교",
            xaxis_title="추천 순위",
            yaxis_title="코사인 유사도",
            yaxis=dict(range=[0, 1.05]),
            height=360,
            margin=dict(l=20, r=20, t=45, b=25),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        st.plotly_chart(fig, width="stretch")

    with c_right:
        common_all_3 = [t for t, c in title_counts.items() if c == 3]
        common_2 = [t for t, c in title_counts.items() if c == 2]
        st.markdown("**모델 간 공통 추천 현황**")
        st.write(f"- 3개 모델 모두 추천: **{', '.join(common_all_3) if common_all_3 else '없음'}**")
        st.write(f"- 2개 모델 공통 추천: **{', '.join(common_2) if common_2 else '없음'}**")

        combined_table = pd.concat(
            [
                res_tfidf.assign(모델="TF-IDF"),
                res_w2v.assign(모델="Word2Vec"),
                res_sbert.assign(모델="Sentence-BERT"),
            ],
            ignore_index=True,
        )[["모델", "순위", "제목", "장르", "유사도", "공통장르", "공통키워드"]]
        combined_table["유사도"] = combined_table["유사도"].round(4)

        csv_bytes = combined_table.to_csv(index=False).encode("utf-8-sig")
        st.download_button(
            label="현재 영화 모델별 Top-5 비교표 CSV 다운로드",
            data=csv_bytes,
            file_name=f"recommendation_{sel['id']}.csv",
            mime="text/csv",
            width="stretch",
        )
        st.dataframe(combined_table[["모델", "순위", "제목", "유사도"]], hide_index=True, height=220, width="stretch")


if __name__ == "__main__":
    main()
