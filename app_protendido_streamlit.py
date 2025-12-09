import math
import io

import streamlit as st
import pandas as pd
import plotly.graph_objects as go

from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import A4

from protendido_core import (
    TipoSecao,
    ClasseAgressividade,
    NivelProtensao,
    TipoCabo,
    PerdasProtensaoDetalhadas,
    perda_atrito_equivalente_parabolica,
    CATALOGO_PADRAO,
    dimensionar_viga,
    avaliar_fases_secoes,
    fctk_inf,
)

# ============= FUNÇÕES AUXILIARES ============= #


def sugerir_barras(As_cm2: float) -> str:
    """
    Sugere detalhamento nØd (mm) para uma área As (cm²).
    """
    if As_cm2 <= 1e-3:
        return "—"

    As_req_mm2 = As_cm2 * 100.0
    diametros = [8, 10, 12.5, 16, 20, 22, 25, 32]

    melhor = None  # (n, d, As_tot_cm2, sobra)

    for d in diametros:
        area_bar_mm2 = math.pi * d**2 / 4.0
        for n in range(2, 13):
            As_tot_mm2 = n * area_bar_mm2
            if As_tot_mm2 >= As_req_mm2:
                sobra = As_tot_mm2 - As_req_mm2
                if melhor is None or sobra < melhor[3]:
                    melhor = (n, d, As_tot_mm2 / 100.0, sobra)
                break

    if melhor is None:
        return "(combinação não encontrada)"

    n, d, As_tot_cm2, _ = melhor
    return f"{n} Ø {d} mm (As ≈ {As_tot_cm2:.2f} cm²)"


def _aprox_layout_barras_plot(As_cm2: float) -> tuple[int, float]:
    """
    Versão simplificada só para desenho:
    dado As (cm²), retorna (n_barras, diâmetro_mm).
    """
    if As_cm2 <= 1e-3:
        return 0, 0.0

    As_req_mm2 = As_cm2 * 100.0
    diametros = [8, 10, 12.5, 16, 20, 22, 25, 32]

    melhor = None  # (n, d, sobra_mm2)
    for d in diametros:
        area_bar_mm2 = math.pi * d**2 / 4.0
        for n in range(2, 13):
            As_tot_mm2 = n * area_bar_mm2
            if As_tot_mm2 >= As_req_mm2:
                sobra = As_tot_mm2 - As_req_mm2
                if melhor is None or sobra < melhor[2]:
                    melhor = (n, d, sobra)
                break

    if melhor is None:
        return 0, 0.0

    n, d, _ = melhor
    return n, d


def _distribuir_em_camadas_plot(
    n_total: int,
    x0: float,
    x1: float,
    y_base: float,
    para_baixo: bool,
    max_por_linha: int = 4,
    dy: float = 0.04,
) -> list[tuple[float, float]]:
    """
    Distribui n_total pontos em até 'max_por_linha' por linha,
    espaçados em x entre x0..x1 e em y com passo dy (m).
    Se para_baixo=True as camadas descem; se False as camadas sobem.
    """
    if n_total <= 0:
        return []

    n_por_linha = min(max_por_linha, n_total)
    n_linhas = math.ceil(n_total / n_por_linha)

    largura = max(x1 - x0, 1e-6)
    dx = largura / (n_por_linha + 1)

    pontos = []
    y = y_base
    idx = 0
    for _ in range(n_linhas):
        n_esta = min(n_por_linha, n_total - idx)
        xs = [x0 + dx * (i + 1) for i in range(n_esta)]
        for x in xs:
            pontos.append((x, y))
        idx += n_esta
        if idx >= n_total:
            break
        # próxima linha
        y = y + dy if para_baixo else y - dy

    return pontos


def calcular_e_m_secao(
    tipo_secao: TipoSecao,
    dims: dict,
    cobr_viga_cm: float,
) -> float:
    """
    Replica a lógica geométrica do core para obter e_m no meio do vão:

      - y medido a partir do TOPO, positivo para baixo.
      - y_cg = posição do CG a partir do topo.
      - cabo no meio do vão: y_cabo_meio = h - c_nom
      - e_m = y_cg - y_cabo_meio  (sinal negativo = cabo abaixo do CG,
                                   mas para atrito usamos apenas o módulo)

    Retorna e_m em metros.
    """
    bw = dims["bw"]
    h = dims["h"]
    bf_sup = dims.get("bf_sup", bw)
    hf_sup = dims.get("hf_sup", 0.0)
    bf_inf = dims.get("bf_inf", bw)
    hf_inf = dims.get("hf_inf", 0.0)

    # CG da seção
    if tipo_secao == TipoSecao.RETANGULAR:
        y_cg = h / 2.0
    else:
        partes = []

        # mesa superior (se existir)
        if hf_sup > 0.0:
            y_fs = hf_sup / 2.0  # centro da mesa sup (do topo)
            partes.append((bf_sup, hf_sup, y_fs))

        # alma
        alma_alt = h - hf_sup - hf_inf
        y_w = hf_sup + alma_alt / 2.0  # centro da alma
        partes.append((bw, alma_alt, y_w))

        # mesa inferior (se existir)
        if hf_inf > 0.0:
            y_fi = h - hf_inf / 2.0  # centro da mesa inf
            partes.append((bf_inf, hf_inf, y_fi))

        A_total = sum(b * hret for (b, hret, _) in partes)
        y_cg = sum(b * hret * y for (b, hret, y) in partes) / A_total

    # posição do cabo no meio do vão (cobrimento inferior)
    c_nom = cobr_viga_cm / 100.0
    y_cabo_meio = h - c_nom

    e_m = y_cg - y_cabo_meio
    return e_m


def plot_secao(secao, As_pos_cm2, As_neg_cm2, Ap_cm2, cobr_viga_cm, n_cordoalhas):
    """
    Desenha a seção transversal:
      - contorno (retangular, T ou I)
      - CG
      - armadura passiva positiva (inferior)
      - armadura passiva negativa (superior)
      - cordoalhas
      - estribos
      - cotas básicas
    """

    h = secao.h
    bw = secao.bw
    bf_sup = getattr(secao, "bf_sup", bw)
    hf_sup = getattr(secao, "hf_sup", 0.0)
    bf_inf = getattr(secao, "bf_inf", bw)
    hf_inf = getattr(secao, "hf_inf", 0.0)
    ycg = secao.y_cg  # do topo para baixo (m)

    B = max(bw, bf_sup, bf_inf)

    # Alma centralizada
    x_web0 = (B - bw) / 2.0
    x_web1 = x_web0 + bw

    # Mesa superior centralizada
    if hf_sup > 0:
        x_sup0 = (B - bf_sup) / 2.0
        x_sup1 = x_sup0 + bf_sup
    else:
        x_sup0, x_sup1 = x_web0, x_web1

    # Mesa inferior centralizada
    if hf_inf > 0:
        x_inf0 = (B - bf_inf) / 2.0
        x_inf1 = x_inf0 + bf_inf
    else:
        x_inf0, x_inf1 = x_web0, x_web1

    fig = go.Figure()

    # ---------------------------
    # Cobrimento interno e estribos
    # ---------------------------
    c_int = max(0.02, cobr_viga_cm / 100.0)  # m (>= 2 cm)

    # Contorno da seção
    if secao.tipo == TipoSecao.RETANGULAR:
        fig.add_shape(
            type="rect",
            x0=x_web0,
            y0=0.0,
            x1=x_web1,
            y1=h,
            line=dict(width=2, color="black"),
        )
        x_min = x_web0
        x_max = x_web1
    else:
        x_min = 0.0
        x_max = B

        # Mesa superior
        if hf_sup > 0:
            fig.add_shape(
                type="rect",
                x0=x_sup0,
                y0=0.0,
                x1=x_sup1,
                y1=hf_sup,
                line=dict(width=2, color="black"),
            )
        # Alma
        alma_alt = h - hf_sup - hf_inf
        fig.add_shape(
            type="rect",
            x0=x_web0,
            y0=hf_sup,
            x1=x_web1,
            y1=hf_sup + alma_alt,
            line=dict(width=2, color="black"),
        )
        # Mesa inferior
        if hf_inf > 0:
            fig.add_shape(
                type="rect",
                x0=x_inf0,
                y0=h - hf_inf,
                x1=x_inf1,
                y1=h,
                line=dict(width=2, color="black"),
            )

    # Estribos (retângulo interno)
    st_x0 = x_web0 + c_int
    st_x1 = x_web1 - c_int
    st_y0 = 0.0 + c_int
    st_y1 = h - c_int
    if st_x1 > st_x0 and st_y1 > st_y0:
        fig.add_shape(
            type="rect",
            x0=st_x0,
            y0=st_y0,
            x1=st_x1,
            y1=st_y1,
            line=dict(width=1.5, color="black", dash="dot"),
        )

    # CG
    x_cg = (x_web0 + x_web1) / 2.0
    fig.add_annotation(
        x=x_cg,
        y=ycg,
        text="CG",
        showarrow=False,
        yshift=-10,
        font=dict(size=11, color="black"),
        bgcolor="white",
        bordercolor="black",
        borderwidth=0.5,
    )

    # 1) Armadura inferior
    n_pos, d_pos_mm = _aprox_layout_barras_plot(As_pos_cm2)
    d_pos_m = d_pos_mm / 1000.0 if d_pos_mm > 0 else 0.016

    x0_barras_inf = x_web0 + c_int
    x1_barras_inf = x_web1 - c_int

    c_nom_m = cobr_viga_cm / 100.0
    y_base_inf = h - c_nom_m - 0.5 * d_pos_m

    pts_pos = []
    if n_pos > 0:
        pts_pos = _distribuir_em_camadas_plot(
            n_total=n_pos,
            x0=x0_barras_inf,
            x1=x1_barras_inf,
            y_base=y_base_inf,
            para_baixo=False,
            max_por_linha=4,
            dy=0.04,
        )
        fig.add_trace(
            go.Scatter(
                x=[p[0] for p in pts_pos],
                y=[p[1] for p in pts_pos],
                mode="markers",
                marker=dict(symbol="circle", size=10, color="black"),
                showlegend=False,
            )
        )

    # 2) Cordoalhas
    d_cab_m = 0.015
    gap_livre = 0.02

    if n_pos > 0:
        y_inf_mais_alta = min(p[1] for p in pts_pos)
        y_cabos = y_inf_mais_alta - gap_livre - 0.5 * d_cab_m
    else:
        y_cabos = h - c_nom_m - 0.5 * d_cab_m

    if Ap_cm2 > 0.01 and n_cordoalhas > 0:
        x0_cab = x_web0 + c_int
        x1_cab = x_web1 - c_int
        largura_util = max(x1_cab - x0_cab, 1e-6)
        dx_cab = largura_util / (n_cordoalhas + 1)

        xs_cabos = [x0_cab + dx_cab * (i + 1) for i in range(n_cordoalhas)]

        fig.add_trace(
            go.Scatter(
                x=xs_cabos,
                y=[y_cabos] * len(xs_cabos),
                mode="markers",
                marker=dict(
                    symbol="square",
                    size=9,
                    color="white",
                    line=dict(width=1.5, color="black"),
                ),
                showlegend=False,
            )
        )

        if n_cordoalhas >= 2:
            xs_sorted = sorted(xs_cabos)
            s_m = xs_sorted[1] - xs_sorted[0]
            s_cm = s_m * 100.0
            fig.add_annotation(
                x=(xs_sorted[0] + xs_sorted[-1]) / 2.0,
                y=y_cabos + 0.05 * h,
                text=f"s_cordoalhas ≈ {s_cm:.0f} cm",
                showarrow=False,
                font=dict(size=9, color="black"),
                bgcolor="white",
                bordercolor="black",
                borderwidth=0.5,
            )

    # 3) Armadura superior
    n_neg, d_neg_mm = _aprox_layout_barras_plot(As_neg_cm2)
    d_neg_m = d_neg_mm / 1000.0 if d_neg_mm > 0 else 0.016
    x0_barras_sup = x_web0 + c_int
    x1_barras_sup = x_web1 - c_int
    y_base_sup = c_int + 0.5 * d_neg_m

    if n_neg > 0:
        pts_neg = _distribuir_em_camadas_plot(
            n_total=n_neg,
            x0=x0_barras_sup,
            x1=x1_barras_sup,
            y_base=y_base_sup,
            para_baixo=True,
            max_por_linha=4,
            dy=0.04,
        )
        fig.add_trace(
            go.Scatter(
                x=[p[0] for p in pts_neg],
                y=[p[1] for p in pts_neg],
                mode="markers",
                marker=dict(
                    symbol="circle-open",
                    size=10,
                    line=dict(width=2, color="black"),
                ),
                showlegend=False,
            )
        )

    # Cotas geométricas (simplificado)
    def add_dim_horizontal(fig, x0, x1, y, text):
        if x0 == x1:
            return
        fig.add_shape(
            type="line",
            x0=x0,
            y0=y,
            x1=x1,
            y1=y,
            line=dict(width=1, color="black"),
        )
        tick = 0.03 * h
        fig.add_shape(
            type="line",
            x0=x0,
            y0=y - tick,
            x1=x0,
            y1=y + tick,
            line=dict(width=1, color="black"),
        )
        fig.add_shape(
            type="line",
            x0=x1,
            y0=y - tick,
            x1=x1,
            y1=y + tick,
            line=dict(width=1, color="black"),
        )
        fig.add_annotation(
            x=(x0 + x1) / 2.0,
            y=y,
            text=text,
            showarrow=False,
            yshift=-15,
            font=dict(size=10, color="black"),
            bgcolor="white",
            bordercolor="black",
            borderwidth=0.5,
        )

    def add_dim_vertical(fig, x, y0, y1, text):
        if y0 == y1:
            return
        fig.add_shape(
            type="line",
            x0=x,
            y0=y0,
            x1=x,
            y1=y1,
            line=dict(width=1, color="black"),
        )
        tick = 0.03 * (B if B > 0 else 1.0)
        fig.add_shape(
            type="line",
            x0=x - tick,
            y0=y0,
            x1=x + tick,
            y1=y0,
            line=dict(width=1, color="black"),
        )
        fig.add_shape(
            type="line",
            x0=x - tick,
            y0=y1,
            x1=x + tick,
            y1=y1,
            line=dict(width=1, color="black"),
        )
        fig.add_annotation(
            x=x,
            y=(y0 + y1) / 2.0,
            text=text,
            showarrow=False,
            xshift=25,
            font=dict(size=10, color="black"),
            bgcolor="white",
            bordercolor="black",
            borderwidth=0.5,
        )

    margem_y_inf = h * 0.20
    margem_y_sup = h * 0.20
    margem_x_lat = (x_max - x_min) * 0.25

    add_dim_horizontal(
        fig,
        x0=x_web0,
        x1=x_web1,
        y=h + margem_y_inf * 0.7,
        text=f"bw = {bw:.3f} m",
    )

    if hf_sup > 0 and bf_sup > bw:
        add_dim_horizontal(
            fig,
            x0=x_sup0,
            x1=x_sup1,
            y=-margem_y_sup * 0.5,
            text=f"bf_sup = {bf_sup:.3f} m",
        )

    if hf_inf > 0 and bf_inf > bw:
        add_dim_horizontal(
            fig,
            x0=x_inf0,
            x1=x_inf1,
            y=h + margem_y_inf * 1.2,
            text=f"bf_inf = {bf_inf:.3f} m",
        )

    x_dim_dir = x_max + margem_x_lat
    add_dim_vertical(
        fig,
        x=x_dim_dir,
        y0=0.0,
        y1=h,
        text=f"h = {h:.3f} m",
    )

    fig.update_xaxes(visible=False, showgrid=False, zeroline=False)
    fig.update_yaxes(
        visible=False,
        showgrid=False,
        zeroline=False,
        autorange="reversed",
        scaleanchor="x",
        scaleratio=1,
    )

    fig.update_layout(
        title="Seção transversal da viga",
        font=dict(color="black"),
        showlegend=False,
        margin=dict(l=40, r=40, t=40, b=80),
        width=450,
        height=520,
        paper_bgcolor="white",
        plot_bgcolor="white",
    )

    st.plotly_chart(fig, use_container_width=True)


def plot_tracado_cabo(L, secao, cobr_viga_cm):
    """
    Traçado geométrico do cabo de protensão com cotas de excentricidade nas seções
    S0 ... S10 (simetria ao meio do vão).
    """

    h = secao.h
    ycg = secao.y_cg  # a partir do topo, positivo para baixo

    c_nom = cobr_viga_cm / 100.0
    y_meio_down = h - c_nom
    y_apoio_down = ycg

    escala = 0.10  # 1 unidade vertical = 0,10 m

    y_top_plot = 0.0
    y_bot_plot = h / escala
    y_cg_plot = ycg / escala

    n_pts = 200
    xs = [i * L / (n_pts - 1) for i in range(n_pts)]

    x0, y0 = 0.0, y_apoio_down
    x1, y1 = L / 2.0, y_meio_down
    x2, y2 = L, y_apoio_down

    def y_cabo_down(x: float) -> float:
        L0 = (x - x1) * (x - x2) / ((x0 - x1) * (x0 - x2))
        L1 = (x - x0) * (x - x2) / ((x1 - x0) * (x1 - x2))
        L2 = (x - x0) * (x - x1) / ((x2 - x0) * (x2 - x1))
        return y0 * L0 + y1 * L1 + y2 * L2

    ys_cabo_down = [y_cabo_down(x) for x in xs]
    ys_cabo_plot = [y / escala for y in ys_cabo_down]

    y_cabo_apoio_esq_plot = y_apoio_down / escala
    y_cabo_meio_plot = y_meio_down / escala
    y_cabo_apoio_dir_plot = y_apoio_down / escala

    fig = go.Figure()

    # contorno
    fig.add_shape(
        type="line",
        x0=0.0,
        y0=y_top_plot,
        x1=L,
        y1=y_top_plot,
        line=dict(width=1.5, color="black"),
    )
    fig.add_shape(
        type="line",
        x0=0.0,
        y0=y_bot_plot,
        x1=L,
        y1=y_bot_plot,
        line=dict(width=1.5, color="black"),
    )
    fig.add_shape(
        type="line",
        x0=0.0,
        y0=y_top_plot,
        x1=0.0,
        y1=y_bot_plot,
        line=dict(width=1.5, color="black"),
    )
    fig.add_shape(
        type="line",
        x0=L,
        y0=y_top_plot,
        x1=L,
        y1=y_bot_plot,
        line=dict(width=1.5, color="black"),
    )

    # cabo
    fig.add_trace(
        go.Scatter(
            x=xs,
            y=ys_cabo_plot,
            mode="lines",
            line=dict(width=2, color="black"),
            showlegend=False,
        )
    )

    fig.add_trace(
        go.Scatter(
            x=[0.0, L / 2.0, L],
            y=[y_cabo_apoio_esq_plot, y_cabo_meio_plot, y_cabo_apoio_dir_plot],
            mode="markers",
            marker=dict(symbol="circle", size=6, color="black"),
            showlegend=False,
        )
    )

    # linha do CG
    fig.add_shape(
        type="line",
        x0=0.0,
        y0=y_cg_plot,
        x1=L,
        y1=y_cg_plot,
        line=dict(width=1, color="black", dash="dot"),
    )
    fig.add_annotation(
        x=L * 0.5,
        y=y_cg_plot,
        text="CG",
        showarrow=False,
        yshift=-15,
        font=dict(size=10, color="black"),
        bgcolor="white",
    )

    # cotas de excentricidade
    for i in range(11):
        x_sec = (L / 10.0) * i
        y_cabo_down_i = y_cabo_down(x_sec)
        e_i = y_cabo_down_i - ycg
        e_i_cm = e_i * 100.0

        y_cabo_plot_i = y_cabo_down_i / escala
        dx_cota = 0.03 * L

        fig.add_shape(
            type="line",
            x0=x_sec,
            y0=y_cg_plot,
            x1=x_sec,
            y1=y_cabo_plot_i,
            line=dict(width=1, color="black"),
        )
        fig.add_shape(
            type="line",
            x0=x_sec - dx_cota,
            y0=y_cg_plot,
            x1=x_sec + dx_cota,
            y1=y_cg_plot,
            line=dict(width=1, color="black"),
        )
        fig.add_shape(
            type="line",
            x0=x_sec - dx_cota,
            y0=y_cabo_plot_i,
            x1=x_sec + dx_cota,
            y1=y_cabo_plot_i,
            line=dict(width=1, color="black"),
        )

        nome_sec = f"S{i}"
        fig.add_annotation(
            x=x_sec,
            y=(y_cg_plot + y_cabo_plot_i) / 2.0,
            text=f"e_{nome_sec} = {e_i_cm:.1f} cm",
            showarrow=False,
            font=dict(size=9, color="black"),
            bgcolor="white",
            bordercolor="black",
            borderwidth=0.5,
        )

    fig.add_annotation(
        x=L / 2.0,
        y=y_bot_plot + 0.4,
        text="meio do vão",
        showarrow=False,
        font=dict(size=10, color="black"),
        bgcolor="white",
    )

    fig.update_xaxes(visible=False, showgrid=False, zeroline=False)
    fig.update_yaxes(
        visible=False,
        showgrid=False,
        zeroline=False,
        autorange="reversed",
    )

    fig.update_layout(
        title="Traçado do cabo de protensão",
        font=dict(color="black"),
        showlegend=False,
        margin=dict(l=40, r=40, t=40, b=40),
        height=380,
        paper_bgcolor="white",
        plot_bgcolor="white",
    )

    st.plotly_chart(fig, use_container_width=True)


def avaliar_saque_transporte(res, beta_a: float = 1.4, gamma_f: float = 1.3):
    """
    Tensões para a fase de saque / transporte / montagem (NBR 9062).
    """
    sec = res.secao
    acoes = res.acoes
    L = acoes.L
    gk = acoes.gk

    sec.atualizar_geometria()
    A = sec.A
    Wsup = sec.Wsup
    Winf = sec.Winf

    xs = [0.0, 0.1 * L, 0.2 * L, 0.3 * L, 0.4 * L, 0.5 * L]
    nomes = ["S0", "S1", "S2", "S3", "S4", "S5"]

    q_eq = gamma_f * beta_a * gk  # kN/m

    def M_bi(q: float, x: float) -> float:
        return q * x * (L - x) / 2.0

    P0_kN = res.ELS.P_i_kN
    perdas = res.ELS.perdas
    P_ato_kN = P0_kN * perdas.eta_imediata

    e_m = res.dados_p.e_m
    tipo_cabo = res.dados_p.tipo_cabo

    M_p_ref = P_ato_kN * e_m

    def tensoes_NM(N_kN: float, M_kNm: float):
        sigma_med = -N_kN / (A * 1000.0)
        sigma_f_sup = -M_kNm / (Wsup * 1000.0)
        sigma_f_inf = +M_kNm / (Winf * 1000.0)
        sigma_sup = sigma_med + sigma_f_sup
        sigma_inf = sigma_med + sigma_f_inf
        return sigma_sup, sigma_inf

    lista = []
    for nome, x in zip(nomes, xs):
        if tipo_cabo == TipoCabo.ADERENTE:
            fator = 4.0 * x * (L - x) / (L**2) if L > 0.0 else 0.0
            M_p_x = M_p_ref * fator
        else:
            M_p_x = M_p_ref

        M_ext = M_bi(q_eq, x)
        M_res = M_ext - M_p_x

        sigma_sup, sigma_inf = tensoes_NM(P_ato_kN, M_res)
        lista.append(
            {
                "secao": nome,
                "x": x,
                "sigma_sup": sigma_sup,
                "sigma_inf": sigma_inf,
            }
        )

    return lista


def gerar_planilha_excel(
    res,
    els,
    elu_pos,
    elu_neg,
    cort,
    dur,
    fases,
    fases_saque,
) -> bytes:
    """
    Gera uma planilha Excel com resumo global + ELS/ELU + tensões por seção.
    """
    buffer = io.BytesIO()

    with pd.ExcelWriter(buffer, engine="xlsxwriter") as writer:
        # Resumo global
        df_resumo = pd.DataFrame(
            [
                {
                    "L (m)": res.acoes.L,
                    "Gk (kN/m)": res.acoes.gk,
                    "Qk (kN/m)": res.acoes.qk,
                    "fck (MPa)": res.fck,
                    "fyk (MPa)": res.fyk,
                    "Tipo cabo": res.dados_p.tipo_cabo.name,
                    "Cordoalha": res.dados_p.cordoalha.nome,
                    "n_cordoalhas": els.n_cordoalhas,
                    "Ap_total (cm²)": els.Ap_cm2,
                    "P0 (kN)": els.P_i_kN,
                    "P∞ (kN)": els.P_eff_adot_kN,
                }
            ]
        )
        df_resumo.to_excel(writer, sheet_name="Resumo_Global", index=False)

        # ELS meio do vão
        df_els_meio = pd.DataFrame(
            [
                {
                    "Combinação": "Quase permanente",
                    "M (kNm)": els.M_ELS_D,
                    "σ_sup (MPa)": els.sigma_sup_D_MPa,
                    "σ_inf (MPa)": els.sigma_inf_D_MPa,
                },
                {
                    "Combinação": "Frequente",
                    "M (kNm)": els.M_ELS_F,
                    "σ_sup (MPa)": els.sigma_sup_F_MPa,
                    "σ_inf (MPa)": els.sigma_inf_F_MPa,
                },
                {
                    "Combinação": "Rara",
                    "M (kNm)": els.M_ELS_R,
                    "σ_sup (MPa)": els.sigma_sup_R_MPa,
                    "σ_inf (MPa)": els.sigma_inf_R_MPa,
                },
            ]
        )
        df_els_meio.to_excel(writer, sheet_name="ELS_MeioVao", index=False)

        # ELU flexão
        df_elu_flex = pd.DataFrame(
            [
                {
                    "Região": "Vão (positiva)",
                    "As_t (cm²)": elu_pos.As_t_cm2,
                    "As_c (cm²)": elu_pos.As_c_cm2,
                    "As_min (cm²)": elu_pos.As_min_cm2,
                    "Msd (kNm)": elu_pos.Msd_kNm,
                    "Mrd (kNm)": elu_pos.Mrd_kNm,
                    "OK": elu_pos.ok,
                },
                {
                    "Região": "Apoio (negativa)",
                    "As_t (cm²)": elu_neg.As_t_cm2,
                    "As_c (cm²)": elu_neg.As_c_cm2,
                    "As_min (cm²)": elu_neg.As_min_cm2,
                    "Msd (kNm)": elu_neg.Msd_kNm,
                    "Mrd (kNm)": elu_neg.Mrd_kNm,
                    "OK": elu_neg.ok,
                },
            ]
        )
        df_elu_flex.to_excel(writer, sheet_name="ELU_Flexao", index=False)

        # ELU cortante
        df_elu_cort = pd.DataFrame(
            [
                {
                    "Vsd (kN)": cort.Vsd_kN,
                    "VRd2 (kN)": cort.VRd2_kN,
                    "VRd_total (kN)": cort.VRd_total_kN,
                    "Vc (kN)": cort.Vc_kN,
                    "Vsw_necess (kN)": cort.Vsw_necessario_kN,
                    "Vsw_res (kN)": cort.Vsw_resistente_kN,
                    "OK_biela": cort.ok_biela,
                    "OK_global": cort.ok_geral,
                }
            ]
        )
        df_elu_cort.to_excel(writer, sheet_name="ELU_Cortante", index=False)

        # Durabilidade
        df_durab = pd.DataFrame(
            [
                {
                    "CAA": dur.caa.name,
                    "fck_adot (MPa)": dur.fck_adotado,
                    "fck_min (MPa)": dur.fck_min,
                    "ok_fck": dur.ok_fck,
                    "c_nom (cm)": dur.cobrimento_nominal_cm,
                    "c_min (cm)": dur.cobrimento_min_cm,
                    "ok_cobrimento": dur.ok_cobrimento,
                }
            ]
        )
        df_durab.to_excel(writer, sheet_name="Durabilidade", index=False)

        # Tensões ao longo do vão
        mapas = {
            "Ato": fases["ato"],
            "Vazio": fases["vazio"],
            "Serv_quase_permanente": fases["serv_D"],
            "Serv_frequente": fases["serv_F"],
            "Serv_rara": fases["serv_R"],
            "Saque_transporte": fases_saque,
        }

        for nome_sheet, lista in mapas.items():
            df = pd.DataFrame(lista)
            df.to_excel(writer, sheet_name=nome_sheet[:31], index=False)

    buffer.seek(0)
    return buffer.getvalue()


def gerar_pdf_resumo(res, els, elu_pos, elu_neg, cort, dur) -> bytes:
    """
    Gera um PDF enxuto com resumo global da viga protendida.
    """
    buffer = io.BytesIO()
    c = canvas.Canvas(buffer, pagesize=A4)
    width, height = A4

    x_left = 40
    y = height - 50

    def linha(texto, salto=14):
        nonlocal y
        c.drawString(x_left, y, texto)
        y -= salto
        if y < 50:
            c.showPage()
            y = height - 50

    # Título
    c.setFont("Helvetica-Bold", 14)
    linha("Dimensionamento de viga de concreto protendido (Resumo)")
    y -= 8

    c.setFont("Helvetica", 10)

    linha("")
    linha("Dados básicos da viga:")
    linha(f"- Vão L: {res.acoes.L:.2f} m")
    linha(f"- Gk: {res.acoes.gk:.2f} kN/m")
    linha(f"- Qk: {res.acoes.qk:.2f} kN/m")
    linha(f"- fck: {res.fck:.1f} MPa")
    linha(f"- fyk: {res.fyk:.1f} MPa")
    linha(f"- Classe de agressividade ambiental: {res.durabilidade.caa.name}")

    linha("")
    linha("Protensão (ELS):")
    linha(f"- Tipo de cabo: {res.dados_p.tipo_cabo.name}")
    linha(f"- Cabo: {res.dados_p.cordoalha.nome}")
    linha(f"- Nº cordoalhas: {els.n_cordoalhas}")
    linha(f"- Ap total: {els.Ap_cm2:.2f} cm²")
    linha(f"- σp0 adotada: {els.sigma_p0_MPa:.1f} MPa")
    linha(f"- P0 inicial: {els.P_i_kN:.1f} kN")
    linha(f"- P∞ efetiva: {els.P_eff_adot_kN:.1f} kN")

    linha("")
    linha("Estados-limites de serviço (ELS):")
    linha(f"- M_ELS,qp: {els.M_ELS_D:.1f} kNm")
    linha(f"- M_ELS,freq: {els.M_ELS_F:.1f} kNm")
    linha(f"- M_ELS,rara: {els.M_ELS_R:.1f} kNm")
    linha(f"- ELS global: {'OK' if els.els_ok else 'NÃO OK'}")

    linha("")
    linha("ELU – Flexão positiva (vão):")
    linha(f"- As,inf: {elu_pos.As_t_cm2:.2f} cm²")
    linha(f"- As,min (vão): {elu_pos.As_min_cm2:.2f} cm²")
    linha(f"- Msd: {elu_pos.Msd_kNm:.1f} kNm")
    linha(f"- MRd: {elu_pos.Mrd_kNm:.1f} kNm")
    linha(f"- Verificação: {'OK' if elu_pos.ok else 'NÃO OK'}")

    linha("")
    linha("ELU – Flexão negativa (apoios):")
    if elu_neg.Msd_kNm <= 0.0:
        linha("- Momento negativo informado ≤ 0 → sem armadura negativa calculada.")
    else:
        linha(f"- As,sup: {elu_neg.As_t_cm2:.2f} cm²")
        linha(f"- As,min (apoio): {elu_neg.As_min_cm2:.2f} cm²")
        linha(f"- Msd,neg: {elu_neg.Msd_kNm:.1f} kNm")
        linha(f"- MRd,neg: {elu_neg.Mrd_kNm:.1f} kNm")
        linha(f"- Verificação: {'OK' if elu_neg.ok else 'NÃO OK'}")

    linha("")
    linha("ELU – Cortante (apoios):")
    linha(f"- Vsd: {cort.Vsd_kN:.2f} kN")
    linha(f"- VRd2 (biela): {cort.VRd2_kN:.2f} kN")
    linha(f"- VRd,total: {cort.VRd_total_kN:.2f} kN")
    linha(f"- Verificação global: {'OK' if cort.ok_geral else 'NÃO OK'}")

    linha("")
    linha("Durabilidade (NBR 6118):")
    linha(
        f"- fck adotado: {dur.fck_adotado:.1f} MPa "
        f"(mín: {dur.fck_min:.1f} MPa)"
    )
    linha(
        f"- c_nom adotado: {dur.cobrimento_nominal_cm:.2f} cm "
        f"(mín: {dur.cobrimento_min_cm:.2f} cm)"
    )
    linha(f"- fck OK: {'OK' if dur.ok_fck else 'NÃO OK'}")
    linha(f"- cobrimento OK: {'OK' if dur.ok_cobrimento else 'NÃO OK'}")

    c.showPage()
    c.save()
    buffer.seek(0)
    return buffer.getvalue()


# ============= APP STREAMLIT ============= #


def main():
    st.set_page_config(
        page_title="Viga de concreto protendido",
        page_icon="📐",
        layout="wide",
    )

    # CSS leve pra acabamento
    st.markdown(
        """
        <style>
        .section-title {
            font-size: 20px;
            font-weight: 600;
            margin-top: 0.5rem;
            margin-bottom: 0.25rem;
        }
        .status-ok {
            color: #0a8a0a;
            font-weight: 600;
        }
        .status-bad {
            color: #b00000;
            font-weight: 600;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.title("Dimensionamento de viga de concreto protendido")
    st.caption(
        "Ferramenta baseada na NBR 6118 e NBR 9062 para dimensionamento de vigas "
        "protendidas (ELS, ELU, cortante e durabilidade)."
    )

    # ---------- SIDEBAR ---------- #
    with st.sidebar:
        st.header("Dados de entrada")

        # 1) Geometria
        st.markdown("<div class='section-title'>1. Geometria da seção</div>", unsafe_allow_html=True)
        tipo_secao_str = st.selectbox("Tipo de seção", ["Retangular", "T", "I"])

        if tipo_secao_str == "Retangular":
            bw = st.number_input("bw (m)", value=0.30, min_value=0.05, step=0.05)
            h = st.number_input("h (m)", value=0.80, min_value=0.10, step=0.05)
            dims = {"bw": bw, "h": h}
            tipo_secao = TipoSecao.RETANGULAR
        elif tipo_secao_str == "T":
            bw = st.number_input("bw (m)", value=0.20, min_value=0.05, step=0.05)
            h = st.number_input("h (m)", value=0.80, min_value=0.10, step=0.05)
            bf_sup = st.number_input(
                "bf_sup (m)", value=1.20, min_value=bw, step=0.05
            )
            hf_sup = st.number_input(
                "hf_sup (m)", value=0.12, min_value=0.02, step=0.01
            )
            dims = {"bw": bw, "h": h, "bf_sup": bf_sup, "hf_sup": hf_sup}
            tipo_secao = TipoSecao.T
        else:
            bw = st.number_input("bw (m)", value=0.20, min_value=0.05, step=0.05)
            h = st.number_input("h (m)", value=0.80, min_value=0.10, step=0.05)
            bf_sup = st.number_input(
                "bf_sup (m)", value=0.60, min_value=bw, step=0.05
            )
            hf_sup = st.number_input(
                "hf_sup (m)", value=0.12, min_value=0.02, step=0.01
            )
            bf_inf = st.number_input(
                "bf_inf (m)", value=0.60, min_value=bw, step=0.05
            )
            hf_inf = st.number_input(
                "hf_inf (m)", value=0.12, min_value=0.02, step=0.01
            )
            dims = {
                "bw": bw,
                "h": h,
                "bf_sup": bf_sup,
                "hf_sup": hf_sup,
                "bf_inf": bf_inf,
                "hf_inf": hf_inf,
            }
            tipo_secao = TipoSecao.I

        # 2) Ações
        st.markdown("<div class='section-title'>2. Ações (viga biapoiada)</div>", unsafe_allow_html=True)
        L = st.number_input("Vão L (m)", value=12.0, min_value=1.0, step=0.5)
        gk = st.number_input("Gk (kN/m)", value=20.0, step=1.0, help="Peso próprio + cargas permanentes.")
        qk = st.number_input("Qk (kN/m)", value=10.0, step=1.0, help="Cargas variáveis (acidentais).")

        # 3) Materiais
        st.markdown("<div class='section-title'>3. Materiais e nível de protensão</div>", unsafe_allow_html=True)
        fck = st.number_input("fck (MPa)", value=40.0, step=5.0)
        fyk = st.number_input("fyk (MPa)", value=500.0, step=50.0)

        caa_str = st.selectbox(
            "Classe de agressividade ambiental", ["I", "II", "III", "IV"]
        )
        if caa_str == "I":
            caa = ClasseAgressividade.I
        elif caa_str == "II":
            caa = ClasseAgressividade.II
        elif caa_str == "III":
            caa = ClasseAgressividade.III
        else:
            caa = ClasseAgressividade.IV

        cobr_viga_cm = st.number_input(
            "Cobrimento nominal da viga/cabos (cm)",
            min_value=2.0,
            max_value=8.0,
            value=3.0,
            step=0.5,
        )

        fpk = st.number_input("fpk da cordoalha (MPa)", value=1900.0, step=50.0)

        nivel_str = st.selectbox(
            "Nível de protensão", ["PARCIAL", "LIMITADA", "COMPLETA"]
        )
        if nivel_str == "PARCIAL":
            nivel_prot = NivelProtensao.PARCIAL
        elif nivel_str == "LIMITADA":
            nivel_prot = NivelProtensao.LIMITADA
        else:
            nivel_prot = NivelProtensao.COMPLETA

        sigma_p0_rel = st.number_input(
            "σp0 / fpk (fração)",
            value=0.75,
            min_value=0.5,
            max_value=0.85,
            step=0.01,
            help="Normalmente entre 0,70 e 0,80 para cordoalhas engraxadas/injetadas.",
        )

        # 4) Protensão / cabo
        st.markdown("<div class='section-title'>4. Cordoalhas / cabos</div>", unsafe_allow_html=True)
        nomes_cabos = [c.nome for c in CATALOGO_PADRAO]
        nome_cabo = st.selectbox("Cabo / cordoalha", nomes_cabos)
        cordo = next(c for c in CATALOGO_PADRAO if c.nome == nome_cabo)

        Msd_neg = st.number_input(
            "Momento negativo nos apoios Msd,neg (kNm)",
            value=0.0,
            step=10.0,
            help="Se não houver engastamento/apoiado rígido, pode ser 0.",
        )

        st.markdown("<div class='section-title'>5. Tipo de protensão</div>", unsafe_allow_html=True)
        tipo_prot_texto = st.selectbox(
            "Tipo de protensão",
            [
                "Pós-tração interna aderente (bainha injetada)",
                "Pós-tração interna não aderente (cabos engraxados)",
                "Protensão externa (cabos fora da viga)",
                "Pré-tração aderente (pistas de protensão)",
            ],
        )

        if "externa" in tipo_prot_texto.lower():
            tipo_cabo = TipoCabo.EXTERNA
        elif "não aderente" in tipo_prot_texto.lower() or "nao aderente" in tipo_prot_texto.lower():
            tipo_cabo = TipoCabo.NAO_ADERENTE
        else:
            tipo_cabo = TipoCabo.ADERENTE

        # 6) Perdas de protensão
        st.markdown("<div class='section-title'>6. Perdas de protensão</div>", unsafe_allow_html=True)

        col_mu, col_k = st.columns(2)
        with col_mu:
            mu_atr = st.number_input(
                "Coeficiente de atrito μ",
                min_value=0.0,
                value=0.20,
                step=0.01,
                format="%.3f",
                help="Depende do sistema cordoalha + bainha (valores típicos ~0,18–0,25).",
            )
        with col_k:
            k_atr = st.number_input(
                "Coeficiente de ondulação k (1/m)",
                min_value=0.0,
                value=0.002,
                step=0.001,
                format="%.4f",
                help="Desvios não intencionais da bainha (wobble).",
            )

        st.caption(
            "Os valores abaixo já vêm com sugestões típicas. "
            "Ajuste apenas se quiser refinar as perdas."
        )

        perdas_box = st.expander("Perdas detalhadas (opcional)", expanded=False)
        with perdas_box:
            col_pi1, col_pi2, col_pi3 = st.columns(3)
            with col_pi1:
                perda_encurt_pct = st.number_input(
                    "Encurtamento elástico (%)",
                    min_value=0.0,
                    max_value=20.0,
                    value=3.0,
                    step=0.5,
                )
            with col_pi2:
                perda_cunhas_pct = st.number_input(
                    "Acomodação de cunhas (%)",
                    min_value=0.0,
                    max_value=10.0,
                    value=2.0,
                    step=0.5,
                )
            with col_pi3:
                perda_outras_imed_pct = st.number_input(
                    "Outras imediatas (%)",
                    min_value=0.0,
                    max_value=10.0,
                    value=0.0,
                    step=0.5,
                )

            col_pp1, col_pp2, col_pp3 = st.columns(3)
            with col_pp1:
                perda_fluencia_pct = st.number_input(
                    "Fluência (%)",
                    min_value=0.0,
                    max_value=30.0,
                    value=10.0,
                    step=1.0,
                )
            with col_pp2:
                perda_retracao_pct = st.number_input(
                    "Retração (%)",
                    min_value=0.0,
                    max_value=20.0,
                    value=5.0,
                    step=1.0,
                )
            with col_pp3:
                perda_relaxacao_pct = st.number_input(
                    "Relaxação (%)",
                    min_value=0.0,
                    max_value=20.0,
                    value=7.0,
                    step=1.0,
                )

        # cálculo interno da perda por atrito equivalente (meio do vão)
        if tipo_cabo == TipoCabo.ADERENTE:
            e_m_est = calcular_e_m_secao(tipo_secao, dims, cobr_viga_cm)
            perda_atrito_frac = perda_atrito_equivalente_parabolica(
                L=L,
                e_m=abs(e_m_est),
                mu=mu_atr,
                k=k_atr,
                x_dest=L / 2.0,
            )
        else:
            perda_atrito_frac = 0.0

        st.caption(
            f"Perda por atrito equivalente (meio do vão): "
            f"≈ {perda_atrito_frac * 100:.1f} %"
        )

        perdas = PerdasProtensaoDetalhadas(
            perda_atrito=perda_atrito_frac,
            perda_encurtamento=perda_encurt_pct / 100.0
            + perda_outras_imed_pct / 100.0,
            perda_cunhas=perda_cunhas_pct / 100.0,
            perda_fluencia=perda_fluencia_pct / 100.0,
            perda_retracao=perda_retracao_pct / 100.0,
            perda_relaxacao=perda_relaxacao_pct / 100.0,
        )

        # 7) Saque / transporte / montagem
        st.markdown("<div class='section-title'>7. Saque / transporte / montagem</div>", unsafe_allow_html=True)
        saque_box = st.expander("Parâmetros NBR 9062 (opcional)", expanded=False)
        with saque_box:
            beta_a = st.number_input(
                "βa (coef. dinâmico – NBR 9062)",
                min_value=1.0,
                max_value=3.0,
                value=1.4,
                step=0.1,
                help=(
                    "βa conforme 5.3.2.2 da NBR 9062. "
                    "Ex.: βa = 1,4 para saque de forma em condições desfavoráveis."
                ),
            )

            gamma_f_dyn = st.number_input(
                "γf (ponderação permanente para manuseio)",
                min_value=1.0,
                max_value=1.5,
                value=1.3,
                step=0.05,
                help="NBR 9062 5.3.2.1 sugere γf = 1,30.",
            )

    # ---------- ÁREA PRINCIPAL ---------- #

    col_info, col_button = st.columns([3, 1])
    with col_info:
        st.markdown(
            """
            **Como usar:**
            1. Informe os dados de geometria, ações, materiais e protensão na barra lateral.  
            2. Clique em **“Dimensionar viga protendida”**.  
            3. Navegue pelas abas de resultados (Resumo, ELS, ELU, Cortante, etc.).  
            4. Use os botões para exportar **Excel** e **PDF**.
            """
        )
    with col_button:
        start_calc = st.button("Dimensionar viga protendida", type="primary", use_container_width=True)

    if not start_calc:
        st.info(
            "Preencha os dados na barra lateral e clique em **“Dimensionar viga protendida”** "
            "para ver os resultados."
        )
        return

    # Quando clica para dimensionar:
    with st.spinner("Dimensionando viga, calculando ELS/ELU e gerando resultados..."):
        try:
            res = dimensionar_viga(
                tipo_secao=tipo_secao,
                dims=dims,
                L=L,
                gk=gk,
                qk=qk,
                fck=fck,
                fyk=fyk,
                caa=caa,
                cobrimento_nominal_cm=cobr_viga_cm,
                nivel=nivel_prot,
                tipo_cabo=tipo_cabo,
                fpk=fpk,
                sigma_p0_rel=sigma_p0_rel,
                perdas=perdas,
                cordoalha=cordo,
                Msd_neg_apoio_kNm=Msd_neg,
            )
        except Exception as e:
            st.error(f"Erro ao dimensionar viga: {e}")
            return

    sec = res.secao
    acoes = res.acoes
    els = res.ELS
    elu_pos = res.ELU_pos
    elu_neg = res.ELU_neg
    cort = res.cortante
    dur = res.durabilidade

    fases = avaliar_fases_secoes(res)
    fases_saque = avaliar_saque_transporte(
        res,
        beta_a=locals().get("beta_a", 1.4),
        gamma_f=locals().get("gamma_f_dyn", 1.3),
    )

    e_m_calc = res.dados_p.e_m
    e_apoio_calc = res.dados_p.e_apoio

    # Flags globais
    ok_els_global = els.els_ok
    ok_elu_pos = elu_pos.ok
    ok_elu_neg = (elu_neg.Msd_kNm <= 0.0) or elu_neg.ok
    ok_cortante = cort.ok_geral
    ok_durab = dur.ok_fck and dur.ok_cobrimento
    ok_global = all([ok_els_global, ok_elu_pos, ok_elu_neg, ok_cortante, ok_durab])

    # ---------- TABS PRINCIPAIS ---------- #
    (
        tab_resumo,
        tab_els,
        tab_elu_flex,
        tab_elu_cort,
        tab_durab,
        tab_tensoes,
        tab_graficos,
    ) = st.tabs(
        [
            "Resumo global",
            "ELS",
            "ELU – Flexão",
            "ELU – Cortante",
            "Durabilidade",
            "Tensões ao longo do vão",
            "Gráficos",
        ]
    )

    # =========================
    # TAB 1 – RESUMO GLOBAL
    # =========================
    with tab_resumo:
        st.subheader("Painel geral da viga protendida")

        col_status = st.columns(5)

        def _badge(idx, ok, texto):
            if ok:
                col_status[idx].success(texto + " ✅")
            else:
                col_status[idx].error(texto + " ❌")

        _badge(0, ok_els_global, "ELS")
        _badge(1, ok_elu_pos, "ELU flexão +")
        _badge(2, ok_elu_neg, "ELU flexão −")
        _badge(3, ok_cortante, "ELU cortante")
        _badge(4, ok_durab, "Durabilidade")

        st.markdown("---")

        if ok_global:
            st.success("Situação global: **OK** – todas as verificações atendidas.")
        else:
            st.error(
                "Situação global: **NÃO OK** – pelo menos uma verificação não foi atendida. "
                "Veja as abas específicas para detalhes."
            )

        # Botões de download
        st.markdown("### Exportação de resultados")
        col_down1, col_down2 = st.columns(2)
        with col_down1:
            try:
                excel_bytes = gerar_planilha_excel(
                    res=res,
                    els=els,
                    elu_pos=elu_pos,
                    elu_neg=elu_neg,
                    cort=cort,
                    dur=dur,
                    fases=fases,
                    fases_saque=fases_saque,
                )
                st.download_button(
                    label="📥 Baixar planilha de resultados (Excel)",
                    data=excel_bytes,
                    file_name="viga_protendida_resultados.xlsx",
                    mime=(
                        "application/vnd.openxmlformats-officedocument."
                        "spreadsheetml.sheet"
                    ),
                    use_container_width=True,
                )
            except Exception as e:
                st.warning(
                    f"Não foi possível gerar a planilha Excel automaticamente. "
                    f"Detalhe técnico: {e}"
                )

        with col_down2:
            try:
                pdf_bytes = gerar_pdf_resumo(
                    res=res,
                    els=els,
                    elu_pos=elu_pos,
                    elu_neg=elu_neg,
                    cort=cort,
                    dur=dur,
                )
                st.download_button(
                    label="📄 Baixar resumo em PDF",
                    data=pdf_bytes,
                    file_name="viga_protendida_resumo.pdf",
                    mime="application/pdf",
                    use_container_width=True,
                )
            except Exception as e:
                st.warning(
                    f"Não foi possível gerar o PDF automaticamente. "
                    f"Detalhe técnico: {e}"
                )

        st.markdown("### Parâmetros principais da protensão")

        cols_top = st.columns(5)
        with cols_top[0]:
            st.metric("nº de cordoalhas", els.n_cordoalhas)
            st.caption(res.dados_p.cordoalha.nome)
        with cols_top[1]:
            st.metric("Ap total", f"{els.Ap_cm2:.2f} cm²")
        with cols_top[2]:
            st.metric("σp0 adotada", f"{els.sigma_p0_MPa:.0f} MPa")
        with cols_top[3]:
            st.metric("P₀ inicial", f"{els.P_i_kN:.1f} kN")
        with cols_top[4]:
            st.metric("P∞ efetiva", f"{els.P_eff_adot_kN:.1f} kN")

        st.caption(
            "P₀: força logo após a protensão, antes das perdas; "
            "P∞: força efetiva após perdas imediatas e progressivas."
        )

        st.markdown("### Geometria & excentricidades")
        col_geom1, col_geom2 = st.columns(2)
        with col_geom1:
            st.write(f"Tipo de cabo: **{res.dados_p.tipo_cabo.name}**")
            st.write(
                f"Cordoalha adotada: **{res.dados_p.cordoalha.nome}** "
                f"(Ap por cabo ≈ {res.dados_p.cordoalha.Ap_cm2:.2f} cm²)"
            )
        with col_geom2:
            st.write(f"Excentricidade no meio do vão (e_m) ≈ **{e_m_calc:.3f} m**")
            st.write(
                f"Excentricidade nos apoios (e_apoio) ≈ **{e_apoio_calc:.3f} m**"
            )
            st.caption(
                "e_m calculado a partir do cobrimento nominal na face inferior; "
                "e_apoio adotado passando pelo CG da seção, definindo traçado parabólico."
            )

    # =========================
    # TAB 2 – ELS
    # =========================
    with tab_els:
        st.subheader("Estados-limites de serviço (ELS)")

        st.markdown(
            "Combinações consideradas (viga biapoiada):  "
            "**Quase permanente (CQP, ψ₂)**, "
            "**Frequente (CF, ψ₁)**, "
            "**Rara (CR)**."
        )

        cols_els = st.columns(3)
        with cols_els[0]:
            st.write(f"M_ELS,qp = **{els.M_ELS_D:.1f} kNm**")
            st.write(f"σ_sup,qp ≈ **{els.sigma_sup_D_MPa:.2f} MPa**")
            st.write(f"σ_inf,qp ≈ **{els.sigma_inf_D_MPa:.2f} MPa**")
        with cols_els[1]:
            st.write(f"M_ELS,freq = **{els.M_ELS_F:.1f} kNm**")
            st.write(f"σ_sup,freq ≈ **{els.sigma_sup_F_MPa:.2f} MPa**")
            st.write(f"σ_inf,freq ≈ **{els.sigma_inf_F_MPa:.2f} MPa**")
        with cols_els[2]:
            st.write(f"M_ELS,rara = **{els.M_ELS_R:.1f} kNm**")
            st.write(f"σ_sup,rara ≈ **{els.sigma_sup_R_MPa:.2f} MPa**")
            st.write(f"σ_inf,rara ≈ **{els.sigma_inf_R_MPa:.2f} MPa**")

        per = els.perdas
        st.markdown("---")
        st.subheader("Perdas de protensão – detalhamento")

        col_p1, col_p2 = st.columns(2)
        with col_p1:
            st.markdown("**Perdas imediatas:**")
            st.write(f"Atrito ≈ **{per.perda_atrito * 100:.2f} %**")
            st.write(
                f"Encurtamento elástico + outras ≈ **{per.perda_encurtamento * 100:.2f} %**"
            )
            st.write(f"Acomodação de cunhas ≈ **{per.perda_cunhas * 100:.2f} %**")
            st.write(
                f"Total imediatas ≈ **{per.perda_imediata_total * 100:.2f} %**"
            )
        with col_p2:
            st.markdown("**Perdas progressivas:**")
            st.write(f"Fluência ≈ **{per.perda_fluencia * 100:.2f} %**")
            st.write(f"Retração ≈ **{per.perda_retracao * 100:.2f} %**")
            st.write(f"Relaxação ≈ **{per.perda_relaxacao * 100:.2f} %**")
            st.write(
                f"Total progressivas ≈ **{per.perda_progressiva_total * 100:.2f} %**"
            )

        st.header(f"Perdas totais ≈ **{(1 - per.eta_total) * 100:.2f} %**")
        if els.els_ok:
            st.success("ELS global: ✅ OK")
        else:
            st.error("ELS global: ❌ NÃO OK")

    # =========================
    # TAB 3 – ELU FLEXÃO
    # =========================
    with tab_elu_flex:
        st.subheader("ELU – Flexão positiva (vão)")

        st.write(
            f"As,passiva inferior (tração) ≈ **{elu_pos.As_t_cm2:.2f} cm²** "
            f"(As,min = {elu_pos.As_min_cm2:.2f} cm²)"
        )
        if elu_pos.As_min_governou:
            st.write("Obs: As foi majorada para atender **As,min** da NBR 6118.")

        if elu_pos.As_c_cm2 > 0.01:
            st.write(
                f"As,passiva superior (compressão) ≈ **{elu_pos.As_c_cm2:.2f} cm²**"
            )
            st.write("Seção com **armadura dupla**.")
        else:
            st.write("Seção com **armadura simples** (apenas tração embaixo).")

        st.write(f"x/d ≈ **{elu_pos.x_rel:.3f}** → domínio ≈ **{elu_pos.dominio}**")
        st.write(
            f"d ≈ **{elu_pos.d_m:.3f} m**, d' ≈ **{elu_pos.d_linha_m:.3f} m**, x ≈ **{elu_pos.x_m:.3f} m**"
        )
        st.write(
            f"Msd = **{elu_pos.Msd_kNm:.1f} kNm**, MRd ≈ **{elu_pos.Mrd_kNm:.1f} kNm**"
        )

        # Progress bar Msd / MRd
        if elu_pos.Mrd_kNm > 0:
            ratio_pos = min(max(elu_pos.Msd_kNm / elu_pos.Mrd_kNm, 0.0), 1.2)
            st.caption(f"Relação solicitação/resistência (vão): {ratio_pos*100:.1f}%")
            st.progress(min(ratio_pos, 1.0))
        if elu_pos.ok:
            st.success("Verificação ELU (vão): ✅ OK")
        else:
            st.error("Verificação ELU (vão): ❌ NÃO OK")

        st.write(
            "Sugestão de detalhamento (armadura inferior): "
            f"**{sugerir_barras(elu_pos.As_t_cm2)}**"
        )

        st.markdown("---")
        st.subheader("ELU – Flexão negativa (apoios)")

        if elu_neg.Msd_kNm <= 0.0:
            st.info(
                "Momento negativo informado ≤ 0 → **sem armadura negativa** calculada."
            )
        else:
            st.write(f"Msd,neg = **{elu_neg.Msd_kNm:.1f} kNm**")
            st.write(
                f"As,passiva superior (negativa, tração) ≈ **{elu_neg.As_t_cm2:.2f} cm²** "
                f"(As,min = {elu_neg.As_min_cm2:.2f} cm²)"
            )
            if elu_neg.As_min_governou:
                st.write(
                    "Obs: armadura negativa foi majorada para atender **As,min**."
                )

            st.write(
                f"x/d ≈ **{elu_neg.x_rel:.3f}** → domínio ≈ **{elu_neg.dominio}**"
            )
            st.write(
                f"d ≈ **{elu_neg.d_m:.3f} m**, d' ≈ **{elu_neg.d_linha_m:.3f} m**, "
                f"x ≈ **{elu_neg.x_m:.3f} m**"
            )
            st.write(f"MRd,neg ≈ **{elu_neg.Mrd_kNm:.1f} kNm**")

            if elu_neg.Mrd_kNm > 0:
                ratio_neg = min(
                    max(abs(elu_neg.Msd_kNm) / abs(elu_neg.Mrd_kNm), 0.0), 1.2
                )
                st.caption(
                    f"Relação solicitação/resistência (apoio): {ratio_neg*100:.1f}%"
                )
                st.progress(min(ratio_neg, 1.0))

            if elu_neg.ok:
                st.success("Verificação ELU (apoios): ✅ OK")
            else:
                st.error("Verificação ELU (apoios): ❌ NÃO OK")

            st.write(
                "Sugestão de detalhamento (armadura negativa): "
                f"**{sugerir_barras(elu_neg.As_t_cm2)}**"
            )

    # =========================
    # TAB 4 – ELU CORTANTE
    # =========================
    with tab_elu_cort:
        st.subheader("ELU – força cortante (apoios)")

        st.write(f"Vsd (apoio) = **{cort.Vsd_kN:.2f} kN**")
        st.write(f"VRd2 (biela comprimida) = **{cort.VRd2_kN:.2f} kN**")
        st.write(
            "Verificação da biela comprimida: "
            f"{'✅ OK (Vsd ≤ VRd2)' if cort.ok_biela else '❌ NÃO OK (Vsd > VRd2)'}"
        )

        if cort.VRd2_kN > 0:
            ratio_vrd2 = min(max(cort.Vsd_kN / cort.VRd2_kN, 0.0), 1.2)
            st.caption(f"Vsd / VRd2: {ratio_vrd2*100:.1f}%")
            st.progress(min(ratio_vrd2, 1.0))

        st.write(f"Parcela do concreto Vc ≈ **{cort.Vc_kN:.2f} kN**")

        if cort.Vsw_necessario_kN <= 0.0:
            st.write(
                "Vsd ≤ Vc ⇒ esforço cortante resistido basicamente pelo concreto; "
                "armadura transversal dimensionada pela **armadura mínima**."
            )
        else:
            st.write(f"Vsw necessário (ELU) = **{cort.Vsw_necessario_kN:.2f} kN**")
            st.write(
                f"Vsw resistente com estribos adotados ≈ "
                f"**{cort.Vsw_resistente_kN:.2f} kN**"
            )
            st.write(
                f"Resistência total em cortante: "
                f"VRd,total = Vc + Vsw,res ≈ **{cort.VRd_total_kN:.2f} kN**"
            )

        if cort.VRd_total_kN > 0:
            ratio_vrdtot = min(max(cort.Vsd_kN / cort.VRd_total_kN, 0.0), 1.2)
            st.caption(f"Vsd / VRd,total: {ratio_vrdtot*100:.1f}%")
            st.progress(min(ratio_vrdtot, 1.0))

        st.write(
            f"Asw/s requerida ≈ **{cort.Asw_s_req_cm2_m:.2f} cm²/m**, "
            f"Asw/s,min ≈ **{cort.Asw_s_min_cm2_m:.2f} cm²/m**"
        )
        st.write(f"Asw/s adotada ≈ **{cort.Asw_s_adot_cm2_m:.2f} cm²/m**")

        s_cm = cort.s_adot_m * 100.0
        s_max_cm = cort.s_max_m * 100.0
        st.write(
            f"Esquema: **{cort.n_ramos} ramos Ø {cort.diam_estribo_mm:.0f} mm** "
            f"(Asw por estribo ≈ {cort.Asw_estribo_cm2:.2f} cm²), "
            f"com espaçamento **c/{s_cm:.0f} cm** "
            f"(limite ≈ c/{s_max_cm:.0f} cm)."
        )

        if cort.ok_geral:
            st.success("Verificação global em cortante: ✅ OK")
        else:
            st.error("Verificação global em cortante: ❌ NÃO OK")

        st.caption(
            "Obs.: no ELU em cortante o app utiliza fcd = fck/γc e fyd = fyk/γs "
            "(γc = 1,40; γs = 1,15), conforme critério simplificado da NBR 6118."
        )

    # =========================
    # TAB 5 – DURABILIDADE
    # =========================
    with tab_durab:
        st.subheader("Durabilidade – verificação NBR 6118")

        caa_label = dur.caa.name

        col_d1, col_d2 = st.columns(2)

        with col_d1:
            st.write(f"CAA adotada: **{caa_label}**")
            st.write(f"fck adotado: **{dur.fck_adotado:.1f} MPa**")
            st.write(
                f"fck mínimo exigido para concreto protendido em CAA {caa_label}: "
                f"**{dur.fck_min:.1f} MPa**"
            )
            if dur.ok_fck:
                st.success("Verificação de fck: ✅ OK")
            else:
                st.error("Verificação de fck: ❌ NÃO OK")

        with col_d2:
            st.write(
                f"Cobrimento nominal adotado c_nom: **{dur.cobrimento_nominal_cm:.2f} cm**"
            )
            st.write(
                f"Cobrimento nominal mínimo para vigas protendidas em CAA {caa_label}: "
                f"**{dur.cobrimento_min_cm:.2f} cm**"
            )
            if dur.ok_cobrimento:
                st.success("Verificação de cobrimento: ✅ OK")
            else:
                st.error("Verificação de cobrimento: ❌ NÃO OK")

    # =========================
    # TAB 6 – TENSÕES AO LONGO DO VÃO
    # =========================
    with tab_tensoes:
        st.subheader("Tensões ao longo do vão (seções S0..S5)")

        abas = st.tabs(
            [
                "Ato da protensão",
                "Estado em vazio (gk + P∞)",
                "Serviço – quase permanente (ELS-D)",
                "Serviço – frequente (ELS-F)",
                "Serviço – rara (ELS-R)",
                "Saque / transporte / montagem",
            ]
        )

        nomes_fases = ["ato", "vazio", "serv_D", "serv_F", "serv_R", "saque"]
        mapa_listas = {
            "ato": fases["ato"],
            "vazio": fases["vazio"],
            "serv_D": fases["serv_D"],
            "serv_F": fases["serv_F"],
            "serv_R": fases["serv_R"],
            "saque": fases_saque,
        }

        fct_inf_lim = fctk_inf(res.fck)
        lim_comp_lim = -0.6 * res.fck

        for aba, nome in zip(abas, nomes_fases):
            with aba:
                lista = mapa_listas[nome]
                df = pd.DataFrame(lista)

                ok_flags = []
                for _, row in df.iterrows():
                    sig_sup = row["sigma_sup"]
                    sig_inf = row["sigma_inf"]

                    sigma_min = min(sig_sup, sig_inf, 0.0)

                    ok_els = (
                        sigma_min >= lim_comp_lim
                        and sig_sup <= fct_inf_lim
                        and sig_inf <= fct_inf_lim
                    )
                    ok_flags.append("✅ OK" if ok_els else "❌ NÃO OK")

                df["Verificação ELS"] = ok_flags

                df = df[["secao", "x", "sigma_sup", "sigma_inf", "Verificação ELS"]]
                df.rename(
                    columns={
                        "secao": "Seção",
                        "x": "x (m)",
                        "sigma_sup": "σ_sup (MPa)",
                        "sigma_inf": "σ_inf (MPa)",
                    },
                    inplace=True,
                )
                st.dataframe(df, use_container_width=True)

                if nome == "saque":
                    st.caption(
                        "Saque / transporte / montagem verificados com "
                        "geq,d = γf · βa · gk (NBR 9062), usando os valores "
                        "informados no painel lateral. Protensão considerada no ato, "
                        "após perdas imediatas."
                    )

    # =========================
    # TAB 7 – GRÁFICOS
    # =========================
    with tab_graficos:
        st.subheader("Representações gráficas")

        col_g1, col_g2 = st.columns(2)
        with col_g1:
            plot_secao(
                secao=sec,
                As_pos_cm2=elu_pos.As_t_cm2,
                As_neg_cm2=(elu_neg.As_t_cm2 if elu_neg.Msd_kNm > 0 else 0.0),
                Ap_cm2=els.Ap_cm2,
                cobr_viga_cm=cobr_viga_cm,
                n_cordoalhas=els.n_cordoalhas,
            )

        with col_g2:
            plot_tracado_cabo(L=L, secao=sec, cobr_viga_cm=cobr_viga_cm)

    # Rodapé
    st.markdown("---")
    st.caption(
        "Ferramenta de dimensionamento de viga de concreto protendido "
        "(NBR 6118) – versão 1.0  \n"
        "PPGEC026 - Fundamentos do Concreto Protendido"
    )


if __name__ == "__main__":
    main()
