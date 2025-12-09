from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum, auto
from typing import Dict, List, Tuple


# ============================================================
#  ENUMS BÁSICOS
# ============================================================

class TipoSecao(Enum):
    RETANGULAR = auto()
    T = auto()
    I = auto()


class ClasseAgressividade(Enum):
    I = auto()
    II = auto()
    III = auto()
    IV = auto()


class NivelProtensao(Enum):
    PARCIAL = auto()
    LIMITADA = auto()
    COMPLETA = auto()


class TipoCabo(Enum):
    ADERENTE = auto()
    NAO_ADERENTE = auto()
    EXTERNA = auto()


# ============================================================
#  PROPRIEDADES DE MATERIAIS AUXILIARES
# ============================================================

def fctm(fck: float) -> float:
    """Resistência média à tração do concreto (MPa) – aprox. NBR 6118."""
    if fck <= 50.0:
        return 0.3 * (fck ** (2.0 / 3.0))
    else:
        return 2.12 * math.log(1.0 + 0.11 * fck)


def fctk_inf(fck: float) -> float:
    """Resistência característica inferior à tração (MPa)."""
    return 0.7 * fctm(fck)


# ============================================================
#  DADOS DE CABOS (CATÁLOGO SIMPLES)
# ============================================================

@dataclass
class Cordoalha:
    nome: str
    Ap_cm2: float  # área em cm²


CATALOGO_PADRAO: List[Cordoalha] = [
    Cordoalha("CP190_12,7 (A ≈ 1,00 cm²)", 1.00),
    Cordoalha("CP190_15,2 (A = 1,40 cm²)", 1.40),
    Cordoalha("CP190_12,5 (A ≈ 0,92 cm²)", 0.92),
]


# ============================================================
#  SEÇÃO TRANSVERSAL
# ============================================================

@dataclass
class SecaoViga:
    tipo: TipoSecao
    bw: float
    h: float
    bf_sup: float = 0.0
    hf_sup: float = 0.0
    bf_inf: float = 0.0
    hf_inf: float = 0.0

    A: float = 0.0
    Iy: float = 0.0
    y_cg: float = 0.0
    Wsup: float = 0.0
    Winf: float = 0.0

    def atualizar_geometria(self) -> None:
        """
        Calcula A, Iy, y_cg, Wsup e Winf.
        Convenção:
          - eixo y medido a partir do TOPO da seção (y=0 no topo, y=h no fundo)
          - y_cg = posição do CG a partir do topo
        Unidades: m, m², m^4, m³.
        """
        if self.tipo == TipoSecao.RETANGULAR:
            # seção retangular simples
            self.A = self.bw * self.h
            self.Iy = self.bw * self.h**3 / 12.0
            self.y_cg = self.h / 2.0

        else:
            partes: List[Tuple[float, float, float]] = []

            # --- mesa superior (se existir) ---
            if self.hf_sup > 0.0:
                # centro a hf_sup/2 abaixo do topo
                y_fs = self.hf_sup / 2.0
                partes.append((self.bf_sup, self.hf_sup, y_fs))

            # --- alma ---
            alma_alt = self.h - self.hf_sup - self.hf_inf
            # começa em y = hf_sup, termina em y = h - hf_inf
            y_w = self.hf_sup + alma_alt / 2.0
            partes.append((self.bw, alma_alt, y_w))

            # --- mesa inferior (se existir) ---
            if self.hf_inf > 0.0:
                # centro em h - hf_inf/2 (medido a partir do topo)
                y_fi = self.h - self.hf_inf / 2.0
                partes.append((self.bf_inf, self.hf_inf, y_fi))

            # Resultantes
            A_total = sum(b * hret for (b, hret, _) in partes)
            y_cg = sum(b * hret * y for (b, hret, y) in partes) / A_total

            Iy_total = 0.0
            for (b, hret, y) in partes:
                Iy_cent = b * hret**3 / 12.0
                Iy_total += Iy_cent + b * hret * (y - y_cg)**2

            self.A = A_total
            self.Iy = Iy_total
            self.y_cg = y_cg

        # módulos resistentes em relação ao CG
        y_sup = self.y_cg        # distância do topo ao CG
        y_inf = self.h - self.y_cg  # distância do CG ao fundo
        self.Wsup = self.Iy / y_sup
        self.Winf = self.Iy / y_inf


# ============================================================
#  AÇÕES NA VIGA
# ============================================================

@dataclass
class Acoes:
    L: float
    gk: float
    qk: float

    M_ELS_D: float
    M_ELS_F: float
    M_ELS_R: float
    M_ELU: float

    @staticmethod
    def cria(L: float, gk: float, qk: float) -> "Acoes":
        psi1 = 0.7
        psi2 = 0.3

        q_D = gk + psi2 * qk
        q_F = gk + psi1 * qk
        q_R = gk + qk

        M_D = q_D * L ** 2 / 8.0
        M_F = q_F * L ** 2 / 8.0
        M_R = q_R * L ** 2 / 8.0

        q_ELU = 1.4 * gk + 1.4 * qk
        M_ELU = q_ELU * L ** 2 / 8.0

        return Acoes(
            L=L,
            gk=gk,
            qk=qk,
            M_ELS_D=M_D,
            M_ELS_F=M_F,
            M_ELS_R=M_R,
            M_ELU=M_ELU,
        )


# ============================================================
#  PERDAS DE PROTENSÃO – DETALHADAS
# ============================================================

@dataclass
class PerdasProtensaoDetalhadas:
    """
    Todos os valores são FRAÇÕES (0.11 = 11%).
    """
    perda_atrito: float
    perda_encurtamento: float
    perda_cunhas: float
    perda_fluencia: float
    perda_retracao: float
    perda_relaxacao: float

    @property
    def perda_imediata_total(self) -> float:
        return self.perda_atrito + self.perda_encurtamento + self.perda_cunhas

    @property
    def perda_progressiva_total(self) -> float:
        return self.perda_fluencia + self.perda_retracao + self.perda_relaxacao

    @property
    def eta_imediata(self) -> float:
        return 1.0 - self.perda_imediata_total

    @property
    def eta_progressiva(self) -> float:
        return 1.0 - self.perda_progressiva_total

    @property
    def eta_total(self) -> float:
        return self.eta_imediata * self.eta_progressiva


def perda_atrito_equivalente_parabolica(
    L: float,
    e_m: float,
    mu: float,
    k: float,
    x_dest: float | None = None,
) -> float:
    """
    Calcula a perda por atrito equivalente (fração, ex: 0.10 = 10%)
    para um cabo PARABÓLICO SIMÉTRICO:

      e(0)   = 0
      e(L/2) = e_m   (máxima excentricidade no meio do vão)
      e(L)   = 0

    Fórmula de atrito: P(x) = P0 * exp(-(μ θ + k x))
    Retorna:
      perda_atrito ≈ 1 - P(x_dest)/P0, limitada entre 0 e 0,99.
    """
    if L <= 0.0:
        return 0.0

    if x_dest is None:
        x_dest = L / 2.0

    # inclinação no apoio (pequenos ângulos: θ ≈ e'(0))
    slope_apoio = 4.0 * e_m / L       # adimensional ~ rad

    theta_total = abs(slope_apoio)    # em rad (aprox.)

    termo = mu * theta_total + k * x_dest
    if termo <= 0.0:
        return 0.0

    perda = 1.0 - math.exp(-termo)
    # limita por segurança
    if perda < 0.0:
        perda = 0.0
    if perda > 0.99:
        perda = 0.99

    return perda


# ============================================================
#  DADOS DA PROTENSÃO E RESULTADO ELS
# ============================================================

@dataclass
class DadosProtensao:
    fpk: float
    sigma_p0_rel: float
    cordoalha: Cordoalha
    perdas: PerdasProtensaoDetalhadas
    nivel: NivelProtensao
    tipo_cabo: TipoCabo
    e_m: float
    e_apoio: float


@dataclass
class ResultadoELS:
    n_cordoalhas: int
    Ap_cm2: float
    sigma_p0_MPa: float
    P_i_kN: float
    P_eff_adot_kN: float

    perdas: PerdasProtensaoDetalhadas

    M_ELS_D: float
    M_ELS_F: float
    M_ELS_R: float

    sigma_sup_D_MPa: float
    sigma_inf_D_MPa: float
    sigma_sup_F_MPa: float
    sigma_inf_F_MPa: float
    sigma_sup_R_MPa: float
    sigma_inf_R_MPa: float

    els_ok: bool


# ============================================================
#  RESULTADOS ELU FLEXÃO
# ============================================================

@dataclass
class ResultadoELU:
    Msd_kNm: float
    As_t_cm2: float
    As_c_cm2: float
    As_min_cm2: float
    As_min_governou: bool
    d_m: float
    d_linha_m: float
    x_m: float
    x_rel: float
    dominio: int
    Mrd_kNm: float
    ok: bool


# ============================================================
#  RESULTADO CORTANTE (ELU)
# ============================================================

@dataclass
class ResultadoCortante:
    Vsd_kN: float
    VRd2_kN: float
    ok_biela: bool

    Vc_kN: float
    Vsw_necessario_kN: float

    Asw_s_req_cm2_m: float
    Asw_s_min_cm2_m: float
    Asw_s_adot_cm2_m: float

    diam_estribo_mm: float
    n_ramos: int
    Asw_estribo_cm2: float

    s_calc_m: float
    s_max_m: float
    s_adot_m: float

    Vsw_resistente_kN: float
    VRd_total_kN: float

    ok_geral: bool


# ============================================================
#  RESULTADO DURABILIDADE
# ============================================================

@dataclass
class ResultadoDurabilidade:
    caa: ClasseAgressividade
    fck_adotado: float
    fck_min: float
    ok_fck: bool
    cobrimento_nominal_cm: float
    cobrimento_min_cm: float
    ok_cobrimento: bool


# ============================================================
#  RESULTADO GLOBAL DA VIGA
# ============================================================

@dataclass
class ResultadoViga:
    secao: SecaoViga
    acoes: Acoes
    fck: float
    fyk: float
    caa: ClasseAgressividade
    dados_p: DadosProtensao

    ELS: ResultadoELS
    ELU_pos: ResultadoELU
    ELU_neg: ResultadoELU
    cortante: ResultadoCortante

    durabilidade: ResultadoDurabilidade


# ============================================================
#  DIMENSIONAMENTO – ELS / PROTENSÃO
# ============================================================

def dimensionar_protensao_ELS(
    sec: SecaoViga,
    acoes: Acoes,
    fck: float,
    dados: DadosProtensao,
) -> ResultadoELS:
    """
    Dimensiona número de cordoalhas por iteração:
    - para n = 1..n_max:
        * calcula P0 a partir de σp0 e Ap_tot (em cm²)
        * aplica perdas detalhadas → P_eff
        * calcula tensões em D/F/R
        * testa critérios de ELS
      escolhe o MENOR n que satisfaz ELS.
    """
    sec.atualizar_geometria()

    e_m = dados.e_m
    Ap_cabo_cm2 = dados.cordoalha.Ap_cm2
    fpk = dados.fpk
    sigma_p0_rel = dados.sigma_p0_rel
    perdas = dados.perdas

    A = sec.A
    Wsup = sec.Wsup
    Winf = sec.Winf

    fct_inf = fctk_inf(fck)

    M_D = acoes.M_ELS_D
    M_F = acoes.M_ELS_F
    M_R = acoes.M_ELS_R

    def calcular_tensoes(P_eff_kN: float):
        # momento da protensão no meio do vão
        M_p = P_eff_kN * e_m

        M_D_res = M_D - M_p
        M_F_res = M_F - M_p
        M_R_res = M_R - M_p

        def tensoes(M_kNm: float) -> Tuple[float, float]:
            # σ_med em MPa – compressão NEGATIVA
            sigma_med = - P_eff_kN / (A * 1000.0)
            # flexão: M[kNm] / (W[m³]*1000)
            sigma_f_sup = - M_kNm / (Wsup * 1000.0)
            sigma_f_inf = + M_kNm / (Winf * 1000.0)
            sigma_sup = sigma_med + sigma_f_sup
            sigma_inf = sigma_med + sigma_f_inf
            return sigma_sup, sigma_inf

        sig_sup_D, sig_inf_D = tensoes(M_D_res)
        sig_sup_F, sig_inf_F = tensoes(M_F_res)
        sig_sup_R, sig_inf_R = tensoes(M_R_res)

        return (
            sig_sup_D,
            sig_inf_D,
            sig_sup_F,
            sig_inf_F,
            sig_sup_R,
            sig_inf_R,
        )

    def verifica_ELS(P_eff_kN: float) -> Tuple[bool, Dict[str, float]]:
        (
            sig_sup_D,
            sig_inf_D,
            sig_sup_F,
            sig_inf_F,
            sig_sup_R,
            sig_inf_R,
        ) = calcular_tensoes(P_eff_kN)

        lim_comp = -0.6 * fck
        ok = True

        # compressão máxima (D/F)
        if sig_sup_D < lim_comp or sig_inf_D < lim_comp:
            ok = False
        if sig_sup_F < lim_comp or sig_inf_F < lim_comp:
            ok = False

        # tração em R limitada por fctk,inf
        if sig_sup_R > fct_inf or sig_inf_R > fct_inf:
            ok = False

        sigmas = {
            "sigma_sup_D": sig_sup_D,
            "sigma_inf_D": sig_inf_D,
            "sigma_sup_F": sig_sup_F,
            "sigma_inf_F": sig_inf_F,
            "sigma_sup_R": sig_sup_R,
            "sigma_inf_R": sig_inf_R,
        }
        return ok, sigmas

    n_escolhido = 1
    melhor_sigmas: Dict[str, float] = {}

    n_max = 40
    P_i_kN = 0.0
    P_eff_final_kN = 0.0

    for n in range(1, n_max + 1):
        Ap_tot_cm2 = n * Ap_cabo_cm2
        sigma_p0 = sigma_p0_rel * fpk  # MPa

        # Ap em cm²:
        # P0[kN] = σp0[MPa] * Ap[cm²] * 0,1
        P0_kN = sigma_p0 * Ap_tot_cm2 * 0.1
        P_eff_kN = P0_kN * perdas.eta_total

        ok_els, sigmas = verifica_ELS(P_eff_kN)

        n_escolhido = n
        melhor_sigmas = sigmas
        P_i_kN = P0_kN
        P_eff_final_kN = P_eff_kN

        if ok_els:
            break

    Ap_tot_cm2 = n_escolhido * Ap_cabo_cm2
    sigma_p0 = sigma_p0_rel * fpk

    sig_sup_D = melhor_sigmas["sigma_sup_D"]
    sig_inf_D = melhor_sigmas["sigma_inf_D"]
    sig_sup_F = melhor_sigmas["sigma_sup_F"]
    sig_inf_F = melhor_sigmas["sigma_inf_F"]
    sig_sup_R = melhor_sigmas["sigma_sup_R"]
    sig_inf_R = melhor_sigmas["sigma_inf_R"]

    els_ok, _ = verifica_ELS(P_eff_final_kN)

    return ResultadoELS(
        n_cordoalhas=n_escolhido,
        Ap_cm2=Ap_tot_cm2,
        sigma_p0_MPa=sigma_p0,
        P_i_kN=P_i_kN,
        P_eff_adot_kN=P_eff_final_kN,
        perdas=perdas,
        M_ELS_D=M_D,
        M_ELS_F=M_F,
        M_ELS_R=M_R,
        sigma_sup_D_MPa=sig_sup_D,
        sigma_inf_D_MPa=sig_inf_D,
        sigma_sup_F_MPa=sig_sup_F,
        sigma_inf_F_MPa=sig_inf_F,
        sigma_sup_R_MPa=sig_sup_R,
        sigma_inf_R_MPa=sig_inf_R,
        els_ok=els_ok,
    )


# ============================================================
#  DIMENSIONAMENTO – ELU FLEXÃO
# ============================================================

def _dimensionar_flexao_ELU(
    bw: float,
    h: float,
    Msd_kNm: float,
    fck: float,
    fyk: float,
) -> ResultadoELU:
    """
    Dimensionamento em ELU (flexão):
      - usa fcd = fck / γc
      - usa fyd = fyk / γs
    γc e γs entram APENAS aqui (ELU), não em ELS.
    """
    if Msd_kNm <= 0.0:
        return ResultadoELU(
            Msd_kNm=Msd_kNm,
            As_t_cm2=0.0,
            As_c_cm2=0.0,
            As_min_cm2=0.0,
            As_min_governou=False,
            d_m=0.0,
            d_linha_m=0.0,
            x_m=0.0,
            x_rel=0.0,
            dominio=2,
            Mrd_kNm=0.0,
            ok=True,
        )

    # COEFICIENTES PARCIAIS DOS MATERIAIS – ELU
    gamma_c = 1.4
    gamma_s = 1.15

    # CONCRETO E AÇO DE CÁLCULO
    fcd = fck / gamma_c   # MPa
    fyd = fyk / gamma_s   # MPa

    # profundidade útil (simplificada) – cobr assumido igual em cima e embaixo
    cobr = 0.05
    d = h - cobr      # m (tracionada)
    d_linha = cobr    # m (comprimida)
    d_mm = d * 1000.0

    # braço de alavanca aproximado (0,9·d) para dimensionamento inicial
    z_mm = 0.9 * d_mm

    # As,t (mm²) – Msd = As·fyd·z  →  As = Msd / (fyd·z)
    As_t_mm2 = Msd_kNm * 1e6 / (fyd * z_mm)
    As_t_cm2 = As_t_mm2 / 100.0

    # ARMADURA MÍNIMA – fórmula da NBR usa fctm(fck) e fyk (característico)
    As_min_cm2 = 0.15 * fctm(fck) / fyk * bw * d * 1e4
    As_min_governou = False
    if As_t_cm2 < As_min_cm2:
        As_t_cm2 = As_min_cm2
        As_min_governou = True

    # verificação do domínio e Mrd real
    As_t_mm2_final = As_t_cm2 * 100.0

    # posição da linha neutra (x) com fcd
    x = As_t_mm2_final * fyd / (0.85 * fcd * bw * 1e6)   # m
    x_rel = x / d if d > 0.0 else 0.0
    dominio = 2 if x_rel <= 0.45 else 3

    # braço de alavanca refinado: z ≈ d − 0,4·x
    z_mm_real = (d - 0.4 * x) * 1000.0 if d > 0.0 else 0.0
    if z_mm_real <= 0.0:
        z_mm_real = 0.9 * d_mm

    # Mrd com As e fyd (ELU)
    Mrd_kNm = As_t_mm2_final * fyd * z_mm_real / 1e6

    ok = Mrd_kNm >= Msd_kNm - 1e-6

    return ResultadoELU(
        Msd_kNm=Msd_kNm,
        As_t_cm2=As_t_cm2,
        As_c_cm2=0.0,
        As_min_cm2=As_min_cm2,
        As_min_governou=As_min_governou,
        d_m=d,
        d_linha_m=d_linha,
        x_m=x,
        x_rel=x_rel,
        dominio=dominio,
        Mrd_kNm=Mrd_kNm,
        ok=ok,
    )


def dimensionar_flexao_ELU_pos(
    sec: SecaoViga,
    acoes: Acoes,
    fck: float,
    fyk: float,
) -> ResultadoELU:
    return _dimensionar_flexao_ELU(
        bw=sec.bw,
        h=sec.h,
        Msd_kNm=acoes.M_ELU,
        fck=fck,
        fyk=fyk,
    )


def dimensionar_flexao_ELU_neg(
    sec: SecaoViga,
    Msd_neg_apoio_kNm: float,
    fck: float,
    fyk: float,
) -> ResultadoELU:
    return _dimensionar_flexao_ELU(
        bw=sec.bw,
        h=sec.h,
        Msd_kNm=abs(Msd_neg_apoio_kNm),
        fck=fck,
        fyk=fyk,
    )


# ============================================================
#  DIMENSIONAMENTO – ELU CORTANTE
# ============================================================

def dimensionar_cortante_ELU(
    secao: SecaoViga,
    acoes: Acoes,
    fck: float,
    fyk: float,
    gamma_c: float = 1.4,
    gamma_s: float = 1.15,
    diam_estribo_mm: float = 8.0,
    n_ramos: int = 2,
) -> ResultadoCortante:
    """
    Dimensionamento de cortante em ELU:

      - Ações de cálculo: qd = 1,4·gk + 1,4·qk (modelo simplificado).
      - Materiais:
          fcd = fck / γc
          fctd = fctk,inf(fck) / γc
          fyd = fyk / γs
      - Verificações:
          • Vsd ≤ VRd2  (biela comprimida)
          • Vsd ≤ Vc + Vsw,resistente  (concreto + estribos adotados)
    """
    L = acoes.L
    gk = acoes.gk
    qk = acoes.qk

    # COMBINAÇÃO DE AÇÕES PARA ELU EM CORTANTE
    gamma_g = 1.4
    gamma_q = 1.4
    qd = gamma_g * gk + gamma_q * qk        # kN/m
    Vsd_kN = qd * L / 2.0                   # kN – esforço cortante no apoio

    bw = secao.bw
    d = 0.9 * secao.h                       # profundidade útil aproximada
    d_mm = d * 1000.0

    # MATERIAIS DE CÁLCULO – ELU
    fcd = fck / gamma_c                     # MPa
    fctd = fctk_inf(fck) / gamma_c          # MPa
    fyd = fyk / gamma_s                     # MPa

    # Fator v2 da NBR 6118 (biela comprimida)
    v2 = 1.0 - fck / 250.0

    # RESISTÊNCIA DA BIELA COMPRIMIDA (VRd2)
    VRd2_kN = 0.27 * v2 * fcd * bw * d * 1e3
    ok_biela = Vsd_kN <= VRd2_kN + 1e-6

    # PARCELA DO CONCRETO Vc (VRd,c simplificada)
    Vc_kN = 0.6 * fctd * bw * d * 1e3

    # CORTANTE QUE DEVE SER RESISTIDA PELA ARMADURA TRANSVERSAL
    if Vsd_kN <= Vc_kN:
        Vsw_necessario_kN = 0.0
    else:
        Vsw_necessario_kN = Vsd_kN - Vc_kN

    # ARMADURA TRANSVERSAL DE CÁLCULO (Asw/s) – usando fyd
    z_mm = 0.9 * d_mm

    if Vsw_necessario_kN <= 0.0:
        Asw_s_req_cm2_m = 0.0
    else:
        # Relação invertida da expressão de Vsw:
        #   Asw/s = 10000 · Vsw / (z_mm · fyd)
        Asw_s_req_cm2_m = 10000.0 * Vsw_necessario_kN / (z_mm * fyd)

    # ARMADURA MÍNIMA em cortante (NBR) – usa fck e fyk (característicos)
    Asw_s_min_cm2_m = 0.08 * math.sqrt(fck) / fyk * bw * 1e4

    # ARMADURA TRANSVERSAL ADOTADA (Asw/s)
    Asw_s_adot_cm2_m = max(Asw_s_req_cm2_m, Asw_s_min_cm2_m)

    # Área de um estribo (n_ramos Ø d) em cm²
    Asw_estribo_mm2 = n_ramos * math.pi * (diam_estribo_mm ** 2) / 4.0
    Asw_estribo_cm2 = Asw_estribo_mm2 / 100.0

    # Espaçamento teórico a partir de Asw/s adotado
    if Asw_s_adot_cm2_m > 0.0:
        s_calc_m = Asw_estribo_cm2 / Asw_s_adot_cm2_m
    else:
        s_calc_m = 0.20  # valor arbitrário quando não há esforço significativo

    # Limites de espaçamento (NBR 6118) – simplificado
    s_lim1 = 0.75 * d
    s_lim2 = 0.60
    s_max_m = min(s_lim1, s_lim2)

    # Espaçamento final adotado
    s_adot_m = min(s_calc_m, s_max_m)
    if s_adot_m > 0.0:
        Asw_s_final_cm2_m = Asw_estribo_cm2 / s_adot_m
    else:
        Asw_s_final_cm2_m = 0.0

    # CORTANTE RESISTENTE PELA ARMADURA ADOTADA
    # Relação compatível com a expressão usada para dimensionar Asw/s:
    #   Asw/s = 10000·Vsw / (z_mm·fyd)  ⇒  Vsw = Asw/s · z_mm · fyd / 10000
    Vsw_resistente_kN = Asw_s_final_cm2_m * z_mm * fyd / 10000.0

    # RESISTÊNCIA TOTAL EM CORTANTE (concreto + estribos)
    VRd_total_kN = Vc_kN + Vsw_resistente_kN

    # VERIFICAÇÃO GLOBAL: biela + armadura
    ok_geral = ok_biela and (Vsd_kN <= VRd_total_kN + 1e-6)

    return ResultadoCortante(
        Vsd_kN=Vsd_kN,
        VRd2_kN=VRd2_kN,
        ok_biela=ok_biela,
        Vc_kN=Vc_kN,
        Vsw_necessario_kN=Vsw_necessario_kN,
        Asw_s_req_cm2_m=Asw_s_req_cm2_m,
        Asw_s_min_cm2_m=Asw_s_min_cm2_m,
        Asw_s_adot_cm2_m=Asw_s_final_cm2_m,
        diam_estribo_mm=diam_estribo_mm,
        n_ramos=n_ramos,
        Asw_estribo_cm2=Asw_estribo_cm2,
        s_calc_m=s_calc_m,
        s_max_m=s_max_m,
        s_adot_m=s_adot_m,
        Vsw_resistente_kN=Vsw_resistente_kN,
        VRd_total_kN=VRd_total_kN,
        ok_geral=ok_geral,
    )


# ============================================================
#  DURABILIDADE – CAA, fck mínimo e cobrimento (NBR 6118)
# ============================================================

def verificar_durabilidade(
    caa: ClasseAgressividade,
    fck: float,
    cobrimento_nominal_cm: float,
) -> ResultadoDurabilidade:
    """
    Verificação simplificada para vigas de CONCRETO PROTENDIDO (CP),
    baseada nas tabelas de durabilidade da NBR 6118:
      - fck mínimo x CAA
      - cobrimento nominal mínimo x CAA

    Valores típicos (podemos refinar depois se quiser):
      CAA I   → fck_min = 25 MPa; c_nom ≈ 3,0 cm
      CAA II  → fck_min = 30 MPa; c_nom ≈ 3,5 cm
      CAA III → fck_min = 35 MPa; c_nom ≈ 4,5 cm
      CAA IV  → fck_min = 40 MPa; c_nom ≈ 5,5 cm
    """
    tabela = {
        ClasseAgressividade.I:  (25.0, 3.0),
        ClasseAgressividade.II: (30.0, 3.5),
        ClasseAgressividade.III:(35.0, 4.5),
        ClasseAgressividade.IV: (40.0, 5.5),
    }

    fck_min, c_nom_min = tabela[caa]

    ok_fck = fck >= fck_min - 1e-9
    ok_cobr = cobrimento_nominal_cm >= c_nom_min - 1e-9

    return ResultadoDurabilidade(
        caa=caa,
        fck_adotado=fck,
        fck_min=fck_min,
        ok_fck=ok_fck,
        cobrimento_nominal_cm=cobrimento_nominal_cm,
        cobrimento_min_cm=c_nom_min,
        ok_cobrimento=ok_cobr,
    )


# ============================================================
#  FUNÇÃO PRINCIPAL: dimensionar_viga
# ============================================================

def dimensionar_viga(
    tipo_secao: TipoSecao,
    dims: Dict[str, float],
    L: float,
    gk: float,
    qk: float,
    fck: float,
    fyk: float,
    caa: ClasseAgressividade,
    cobrimento_nominal_cm: float,
    nivel: NivelProtensao,
    tipo_cabo: TipoCabo,
    fpk: float,
    sigma_p0_rel: float,
    perdas: PerdasProtensaoDetalhadas,
    cordoalha: Cordoalha,
    Msd_neg_apoio_kNm: float,
) -> ResultadoViga:
    # ------------------------
    # Definição da seção
    # ------------------------
    if tipo_secao == TipoSecao.RETANGULAR:
        sec = SecaoViga(
            tipo=TipoSecao.RETANGULAR,
            bw=dims["bw"],
            h=dims["h"],
        )
    elif tipo_secao == TipoSecao.T:
        sec = SecaoViga(
            tipo=TipoSecao.T,
            bw=dims["bw"],
            h=dims["h"],
            bf_sup=dims["bf_sup"],
            hf_sup=dims["hf_sup"],
        )
    else:
        sec = SecaoViga(
            tipo=TipoSecao.I,
            bw=dims["bw"],
            h=dims["h"],
            bf_sup=dims["bf_sup"],
            hf_sup=dims["hf_sup"],
            bf_inf=dims["bf_inf"],
            hf_inf=dims["hf_inf"],
        )

    sec.atualizar_geometria()
    acoes = Acoes.cria(L=L, gk=gk, qk=qk)

    # ------------------------
    # Excentricidades a partir do cobrimento nominal
    # ------------------------
    y_cg = sec.y_cg

    # posição do cabo no meio do vão (m), medido do topo
    y_cabo_meio = sec.h - cobrimento_nominal_cm / 100.0

    # EXCENTRICIDADE:
    #  e_m > 0  → cabo ABAIXO do CG (distância do CG até o cabo)
    e_m = y_cabo_meio - y_cg

    # nos apoios, cabo passando pelo CG
    e_apoio = 0.0

    dados_p = DadosProtensao(
        fpk=fpk,
        sigma_p0_rel=sigma_p0_rel,
        cordoalha=cordoalha,
        perdas=perdas,
        nivel=nivel,
        tipo_cabo=tipo_cabo,
        e_m=e_m,
        e_apoio=e_apoio,
    )

    # ------------------------
    # Dimensionamento
    # ------------------------
    res_els = dimensionar_protensao_ELS(sec, acoes, fck, dados_p)
    res_elu_pos = dimensionar_flexao_ELU_pos(sec, acoes, fck, fyk)
    res_elu_neg = dimensionar_flexao_ELU_neg(sec, Msd_neg_apoio_kNm, fck, fyk)
    res_cort = dimensionar_cortante_ELU(sec, acoes, fck, fyk)

    res_durab = verificar_durabilidade(
        caa=caa,
        fck=fck,
        cobrimento_nominal_cm=cobrimento_nominal_cm,
    )

    return ResultadoViga(
        secao=sec,
        acoes=acoes,
        fck=fck,
        fyk=fyk,
        caa=caa,
        dados_p=dados_p,
        ELS=res_els,
        ELU_pos=res_elu_pos,
        ELU_neg=res_elu_neg,
        cortante=res_cort,
        durabilidade=res_durab,
    )


# ============================================================
#  AVALIAÇÃO DE FASES / SEÇÕES (S0..S5)
# ============================================================

def avaliar_fases_secoes(res: ResultadoViga) -> Dict[str, List[Dict[str, float]]]:
    """
    Gera tensões simplificadas em seções S0..S5 ao longo de METADE do vão:
      - S0: apoio
      - S5: meio do vão (L/2)
    Usamos 6 seções igualmente espaçadas entre 0 e L/2.
      S0: 0
      S1: 0,1 L
      S2: 0,2 L
      S3: 0,3 L
      S4: 0,4 L
      S5: 0,5 L = L/2
    Considera 5 fases: ato, vão vazio, serviço D/F/R.
    Para cabos aderentes, momento de protensão variável; para não aderentes
    / externos, momento praticamente constante.
    """
    sec = res.secao
    acoes = res.acoes
    L = acoes.L
    P_eff = res.ELS.P_eff_adot_kN
    e_m = res.dados_p.e_m
    tipo_cabo = res.dados_p.tipo_cabo

    sec.atualizar_geometria()
    A = sec.A
    Wsup = sec.Wsup
    Winf = sec.Winf

    # agora só até L/2
    xs = [0.0, 0.1 * L, 0.2 * L, 0.3 * L, 0.4 * L, 0.5 * L]
    nomes = ["S0", "S1", "S2", "S3", "S4", "S5"]

    psi1 = 0.7
    psi2 = 0.3
    q_D = acoes.gk + psi2 * acoes.qk
    q_F = acoes.gk + psi1 * acoes.qk
    q_R = acoes.gk + acoes.qk

    def M_bi(q: float, x: float) -> float:
        # momento de viga biapoiada em x (0..L): M = q x (L - x) / 2
        return q * x * (L - x) / 2.0

    def tensoes_NM(N_kN: float, M_kNm: float) -> Tuple[float, float]:
        # N_kN > 0 = compressão → σ_med negativa
        sigma_med = - N_kN / (A * 1000.0)
        sigma_f_sup = - M_kNm / (Wsup * 1000.0)
        sigma_f_inf = + M_kNm / (Winf * 1000.0)
        sigma_sup = sigma_med + sigma_f_sup
        sigma_inf = sigma_med + sigma_f_inf
        return sigma_sup, sigma_inf

    fases: Dict[str, List[Dict[str, float]]] = {
        "ato": [],
        "vazio": [],
        "serv_D": [],
        "serv_F": [],
        "serv_R": [],
    }

    # Momento de protensão de referência no meio do vão (x = L/2)
    M_p_ref = P_eff * e_m

    for nome, x in zip(nomes, xs):
        # Para cabo ADERENTE: momento cresce de 0 (apoio) até M_p_ref (L/2)
        if tipo_cabo == TipoCabo.ADERENTE:
            # forma parabólica ~ qx(L-x)/2, normalizada para valer 1 em L/2
            # f(x) = 4 x (L - x) / L² → f(L/2) = 1
            fator = 4.0 * x * (L - x) / (L ** 2) if L > 0.0 else 0.0
            M_p_x = M_p_ref * fator
        else:
            # cabo não aderente / externo: momento equivalente praticamente constante
            M_p_x = M_p_ref

        # 1) Ato da protensão: só protensão (sem peso próprio)
        sig_sup_ato, sig_inf_ato = tensoes_NM(P_eff, -M_p_x)
        fases["ato"].append(
            {"secao": nome, "x": x, "sigma_sup": sig_sup_ato, "sigma_inf": sig_inf_ato}
        )

        # 2) Vão vazio: peso próprio + protensão
        M_vazio = M_bi(acoes.gk, x) - M_p_x
        sig_sup_v, sig_inf_v = tensoes_NM(P_eff, M_vazio)
        fases["vazio"].append(
            {"secao": nome, "x": x, "sigma_sup": sig_sup_v, "sigma_inf": sig_inf_v}
        )

        # 3) Serviço D
        M_D = M_bi(q_D, x) - M_p_x
        sig_sup_D, sig_inf_D = tensoes_NM(P_eff, M_D)
        fases["serv_D"].append(
            {"secao": nome, "x": x, "sigma_sup": sig_sup_D, "sigma_inf": sig_inf_D}
        )

        # 4) Serviço F
        M_F = M_bi(q_F, x) - M_p_x
        sig_sup_F, sig_inf_F = tensoes_NM(P_eff, M_F)
        fases["serv_F"].append(
            {"secao": nome, "x": x, "sigma_sup": sig_sup_F, "sigma_inf": sig_inf_F}
        )

        # 5) Serviço R
        M_R = M_bi(q_R, x) - M_p_x
        sig_sup_R, sig_inf_R = tensoes_NM(P_eff, M_R)
        fases["serv_R"].append(
            {"secao": nome, "x": x, "sigma_sup": sig_sup_R, "sigma_inf": sig_inf_R}
        )

    return fases