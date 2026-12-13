# -*- coding: utf-8 -*-
"""
VALORIS - wycena firm niepublicznych (polskie MŚP), wersja 3
Dane branżowe i premia za ryzyko Polski: Prof. Aswath Damodaran (NYU Stern), Europa, aktualizacja 2026-01. Dane wolno używać z podaniem źródła; przed użyciem komercyjnym
sprawdź aktualne warunki na pages.stern.nyu.edu/~adamodar.
Narzędzie edukacyjne - nie jest rekomendacją inwestycyjną ani wyceną w rozumieniu przepisów.
"""
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go

# nazwa sektora: (beta lewarowana, E/(D+E), stopa podatku, EV/EBITDA, marża EBIT, marża EBITDA, liczba firm)
# Damodaran, Europa, styczeń 2026 (pliki waccEurope25, vebitdaEurope25, marginEurope25)
SEKTORY = {
    'Advertising': (0.917, 0.654, 0.145, 8.41, 0.1126, 0.1312, 83),
    'Aerospace/Defense': (1.258, 0.922, 0.127, 21.62, 0.1041, 0.1081, 67),
    'Air Transport': (1.132, 0.596, 0.204, 7.65, 0.105, 0.1332, 33),
    'Apparel': (0.832, 0.863, 0.176, 15.23, 0.1875, 0.2064, 109),
    'Auto & Truck': (1.521, 0.408, 0.092, 11.57, 0.039, 0.094, 31),
    'Auto Parts': (1.094, 0.557, 0.144, 5.81, 0.0483, 0.0826, 58),
    'Beverage (Alcoholic)': (0.609, 0.627, 0.147, 9.75, 0.1964, 0.2395, 52),
    'Beverage (Soft)': (0.418, 0.763, 0.173, 12.38, 0.1239, 0.136, 14),
    'Broadcasting': (0.965, 0.734, 0.223, 7.51, 0.0821, 0.115, 18),
    'Brokerage & Investment Banking': (0.73, 0.572, 0.19, 26.62, 0.0073, 0.0074, 69),
    'Building Materials': (1.029, 0.848, 0.154, 14.34, 0.1236, 0.141, 84),
    'Business & Consumer Services': (0.844, 0.764, 0.172, 12.81, 0.0858, 0.1033, 176),
    'Cable TV': (2.643, 0.208, 0.0, 8.48, -0.1277, 0.3738, 2),
    'Chemical (Basic)': (0.743, 0.551, 0.091, 10.71, 0.0284, 0.0939, 58),
    'Chemical (Diversified)': (1.471, 0.613, 0.136, 9.34, 0.0445, 0.0907, 7),
    'Chemical (Specialty)': (1.13, 0.822, 0.13, 12.76, 0.1083, 0.1552, 92),
    'Coal & Related Energy': (0.664, 0.894, 0.075, 2.49, 0.0356, 0.1819, 15),
    'Computer Services': (0.938, 0.866, 0.159, 12.03, 0.0846, 0.0961, 210),
    'Computers/Peripherals': (1.115, 0.925, 0.105, 14.44, 0.1041, 0.1277, 38),
    'Construction Supplies': (1.033, 0.723, 0.193, 11.01, 0.095, 0.1309, 119),
    'Diversified': (0.991, 0.75, 0.162, 14.47, 0.1085, 0.2058, 72),
    'Drugs (Biotechnology)': (1.178, 0.885, 0.027, 16.17, 0.0577, 0.001, 199),
    'Drugs (Pharmaceutical)': (1.174, 0.863, 0.078, 11.96, 0.262, 0.2696, 115),
    'Education': (0.533, 0.829, 0.159, 10.45, 0.1346, 0.1432, 18),
    'Electrical Equipment': (1.09, 0.9, 0.105, 18.94, 0.1125, 0.1201, 146),
    'Electronics (Consumer & Office)': (1.269, 0.943, 0.173, 17.35, 0.1173, 0.1599, 17),
    'Electronics (General)': (1.098, 0.885, 0.104, 17.27, 0.1278, 0.1735, 142),
    'Engineering/Construction': (0.929, 0.671, 0.168, 9.71, 0.059, 0.0727, 160),
    'Entertainment': (0.73, 0.897, 0.05, 22.56, 0.0849, 0.1086, 199),
    'Environmental & Waste Services': (1.057, 0.615, 0.149, 10.37, 0.0641, 0.0962, 48),
    'Farming/Agriculture': (0.487, 0.508, 0.174, 12.31, 0.0746, 0.1176, 46),
    'Food Processing': (0.465, 0.74, 0.135, 12.43, 0.0937, 0.1143, 173),
    'Food Wholesalers': (0.614, 0.475, 0.159, 10.57, 0.0105, 0.019, 11),
    'Furn/Home Furnishings': (0.681, 0.436, 0.178, 9.45, 0.0362, 0.0642, 53),
    'Green & Renewable Energy': (0.718, 0.537, 0.098, 11.91, 0.163, 0.2631, 60),
    'Healthcare Products': (1.256, 0.841, 0.092, 17.0, 0.1379, 0.182, 163),
    'Healthcare Support Services': (0.843, 0.658, 0.139, 12.59, 0.0701, 0.088, 47),
    'Heathcare Information and Technology': (1.186, 0.843, 0.083, 15.92, 0.1349, 0.1675, 89),
    'Homebuilding': (1.467, 0.815, 0.176, 10.6, 0.0985, 0.0973, 36),
    'Hospitals/Healthcare Facilities': (0.706, 0.341, 0.224, 10.23, 0.0655, 0.1078, 29),
    'Hotel/Gaming': (0.922, 0.72, 0.161, 10.92, 0.1413, 0.1684, 103),
    'Household Products': (0.767, 0.874, 0.147, 14.7, 0.1759, 0.1782, 65),
    'Information Services': (0.825, 0.388, 0.195, 5.35, 0.0936, 0.1183, 6),
    'Insurance (General)': (0.773, 0.763, 0.206, 8.07, 0.1483, 0.117, 34),
    'Insurance (Life)': (0.802, 0.524, 0.188, 8.55, 0.169, 0.1423, 15),
    'Insurance (Prop/Cas.)': (0.564, 0.849, 0.2, 10.66, 0.2056, 0.1922, 19),
    'Investments & Asset Management': (0.783, 0.59, 0.075, 10.43, 0.2274, 0.2162, 338),
    'Machinery': (1.117, 0.898, 0.155, 14.98, 0.1171, 0.1297, 210),
    'Metals & Mining': (1.118, 0.766, 0.07, 8.78, 0.0722, 0.1224, 118),
    'Office Equipment & Services': (0.608, 0.765, 0.123, 7.96, 0.0818, 0.1034, 20),
    'Oil/Gas (Integrated)': (0.433, 0.838, 0.403, 5.94, 0.2135, 0.2927, 12),
    'Oil/Gas (Production and Exploration)': (0.951, 0.536, 0.106, 2.66, 0.3821, 0.6021, 83),
    'Oil/Gas Distribution': (0.67, 0.594, 0.084, 9.5, 0.1927, 0.347, 30),
    'Oilfield Svcs/Equip.': (0.902, 0.714, 0.117, 5.7, 0.068, 0.0905, 58),
    'Packaging & Container': (0.769, 0.613, 0.147, 8.34, 0.074, 0.1159, 42),
    'Paper/Forest Products': (0.672, 0.717, 0.104, 11.13, 0.0621, 0.1384, 36),
    'Power': (0.617, 0.624, 0.223, 8.82, 0.1439, 0.1954, 69),
    'Precious Metals': (0.974, 0.923, 0.067, 7.13, 0.2082, 0.2899, 39),
    'Publishing & Newspapers': (0.756, 0.563, 0.134, 7.52, 0.0752, 0.1074, 59),
    'R.E.I.T.': (0.596, 0.57, 0.117, 18.83, 0.5015, 0.4458, 138),
    'Real Estate (Development)': (0.544, 0.556, 0.147, 13.01, 0.0534, 0.0453, 61),
    'Real Estate (General/Diversified)': (0.578, 0.519, 0.124, 24.11, 0.1335, 0.1968, 45),
    'Real Estate (Operations & Services)': (0.663, 0.414, 0.134, 24.55, 0.3765, 0.333, 219),
    'Recreation': (1.017, 0.793, 0.156, 13.52, 0.1186, 0.1634, 59),
    'Reinsurance': (1.174, 0.87, 0.238, 7.61, 0.1432, 0.0449, 4),
    'Restaurant/Dining': (0.711, 0.719, 0.127, 12.15, 0.0555, 0.0692, 38),
    'Retail (Automotive)': (1.043, 0.72, 0.124, 12.36, 0.0244, 0.0344, 22),
    'Retail (Building Supply)': (1.206, 0.616, 0.205, 9.28, 0.0541, 0.061, 26),
    'Retail (Distributors)': (0.887, 0.636, 0.164, 11.64, 0.0848, 0.1019, 117),
    'Retail (General)': (0.976, 0.766, 0.135, 23.64, 0.0431, 0.0552, 31),
    'Retail (Grocery and Food)': (0.98, 0.653, 0.235, 9.73, 0.0355, 0.0488, 34),
    'Retail (REITs)': (0.617, 0.465, 0.144, 15.59, 0.6135, 0.5176, 28),
    'Retail (Special Lines)': (1.155, 0.837, 0.143, 14.06, 0.0792, 0.0908, 105),
    'Rubber& Tires': (0.807, 0.665, 0.219, 6.06, 0.0647, 0.1218, 10),
    'Semiconductor': (1.322, 0.836, 0.064, 13.51, 0.1434, 0.2788, 36),
    'Semiconductor Equip': (1.677, 0.985, 0.138, 27.93, 0.3161, 0.2607, 21),
    'Shipbuilding & Marine': (0.884, 0.682, 0.078, 6.65, 0.0949, 0.1601, 65),
    'Shoe': (1.212, 0.815, 0.1, 18.18, 0.0803, 0.1088, 9),
    'Software (Entertainment)': (1.07, 0.912, 0.083, 17.64, 0.252, 0.2485, 51),
    'Software (Internet)': (0.838, 0.678, 0.134, 9.34, 0.1342, 0.2169, 23),
    'Software (System & Application)': (0.957, 0.937, 0.094, 20.85, 0.1933, 0.1723, 290),
    'Steel': (0.906, 0.709, 0.14, 8.27, 0.0159, 0.0565, 57),
    'Telecom (Wireless)': (0.611, 0.49, 0.182, 8.33, 0.13, 0.2434, 11),
    'Telecom. Equipment': (0.739, 0.876, 0.09, 13.29, 0.0718, 0.086, 50),
    'Telecom. Services': (0.729, 0.522, 0.182, 7.19, 0.162, 0.2733, 62),
    'Tobacco': (0.19, 0.719, 0.211, 9.44, 0.3044, 0.3277, 5),
    'Transportation': (0.778, 0.565, 0.182, 12.6, 0.0721, 0.0839, 56),
    'Transportation (Railroads)': (0.663, 0.708, 0.127, 6.97, -0.0143, 0.0353, 8),
    'Trucking': (0.96, 0.567, 0.186, 9.15, 0.037, 0.0652, 7),
    'Utility (General)': (0.637, 0.521, 0.209, 7.58, 0.1178, 0.1587, 18),
    'Utility (Water)': (0.863, 0.425, 0.182, 14.66, 0.275, 0.3522, 12),
}

st.set_page_config(page_title="VALORIS | Wycena firm niepublicznych", page_icon="◆", layout="wide")
st.markdown("""<style>
.hero{background:linear-gradient(120deg,#0b1f3a 0%,#1d4e89 60%,#2a9d8f 100%);padding:26px 32px;border-radius:16px;margin-bottom:18px}
.hero .logo{font-size:2.3rem;font-weight:800;letter-spacing:.35rem;color:#fff}
.hero .tag{color:#cfe3f5;font-size:1rem;margin-top:2px}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:14px;margin:8px 0 18px}
.card{background:rgba(127,127,127,.09);border-radius:14px;padding:16px 20px;border-left:6px solid #2a9d8f}
.card.main{border-left-color:#1d4e89;background:rgba(29,78,137,.14)}
.card .l{font-size:.78rem;text-transform:uppercase;letter-spacing:.08rem;opacity:.7}
.card .v{font-size:1.9rem;font-weight:750;line-height:1.25}
.card .s{font-size:.85rem;opacity:.7}
</style>""", unsafe_allow_html=True)
st.markdown('<div class="hero"><div class="logo">VALORIS</div><div class="tag">'
            'Wycena firm niepublicznych · DCF · mnożniki rynkowe · wartość majątkowa · scenariusze</div></div>',
            unsafe_allow_html=True)


# ---------------------------------------------------------------- logika
def dcf(rev0, g1, gT, m0, mT, tax, s2c, roicT, wacc, szczegoly=False):
    """DCF na 5 lat + wartość końcowa. Kwoty w mln zł."""
    wacc = max(wacc, gT + 0.01)
    rev, pv, wiersze = rev0, 0.0, []
    for t in range(1, 6):
        g = g1 + (gT - g1) * (t - 1) / 4
        rev_n = rev * (1 + g)
        m = m0 + (mT - m0) * t / 5
        ebit = rev_n * m
        nopat = ebit * (1 - tax) if ebit > 0 else ebit
        reinw = max(rev_n - rev, 0) / s2c
        fcff = nopat - reinw
        df = (1 + wacc) ** -t
        pv += fcff * df
        wiersze.append([t, rev_n, g, m, ebit, nopat, reinw, fcff, df])
        rev = rev_n
    rev_T = rev * (1 + gT)
    nopat_T = rev_T * mT * (1 - tax)
    fcff_T = nopat_T * (1 - gT / roicT)
    tv = fcff_T / (wacc - gT)
    pv_tv = tv * (1 + wacc) ** -5
    ev = pv + pv_tv
    if szczegoly:
        tab = pd.DataFrame(wiersze, columns=["Rok", "Przychody", "Wzrost", "Marża EBIT", "EBIT",
                                             "NOPAT", "Reinwestycje", "FCFF", "Czynnik dyskonta"])
        return ev, pv, pv_tv, tab
    return ev


# ---------------------------------------------------------------- dane wejściowe
with st.sidebar:
    st.header("1. Firma")
    nazwa = st.text_input("Nazwa (opcjonalnie)", "Przykładowa Sp. z o.o.")
    sektor = st.selectbox("Sektor (Damodaran; bez banków - DCF typu FCFF się do nich nie nadaje)", sorted(SEKTORY.keys()),
                          index=sorted(SEKTORY.keys()).index("Business & Consumer Services"))
    rev0 = st.number_input("Przychody ostatni rok (mln zł)", 0.1, 100000.0, 20.0, 0.5)
    ebitda_m = st.number_input("Marża EBITDA ostatni rok (%)", -50.0, 80.0, 11.0, 0.5) / 100
    m0 = st.number_input("Marża EBIT ostatni rok (%)", -50.0, 80.0, 8.0, 0.5) / 100
    dlug_netto = st.number_input("Dług netto (mln zł; ujemny = nadwyżka gotówki)", -1000.0, 10000.0, 3.0, 0.5)

    st.header("2. Prognoza (5 lat)")
    g1 = st.number_input("Wzrost przychodów w roku 1 (%)", -30.0, 100.0, 12.0, 0.5) / 100
    gT = st.number_input("Wzrost długoterminowy (%)", 0.0, 6.0, 2.5, 0.1,
                         help="Nie powinien przekraczać długoterminowego wzrostu nominalnego PKB Polski.") / 100
    mT = st.number_input("Docelowa marża EBIT w roku 5 (%)", -20.0, 60.0, 12.0, 0.5) / 100
    s2c = st.number_input("Przychody / zainwestowany kapitał", 0.3, 10.0, 2.0, 0.1,
                          help="Ile zł dodatkowych przychodów daje 1 zł nowych inwestycji (środki trwałe + kapitał obrotowy). "
                               "Niżej = firma kapitałochłonna.")
    roicT = st.number_input("Rentowność kapitału w nieskończoności (ROIC, %)", 5.0, 40.0, 12.0, 0.5) / 100

    st.header("3. Koszt kapitału")
    rf = st.number_input("Stopa wolna od ryzyka w zł (%)", 0.0, 12.0, 5.3, 0.1,
                         help="Rentowność 10-letnich obligacji Polski ok. 6,0% (11.12.2026) minus spread za ryzyko Polski "
                              "0,72 pp (Damodaran, rating A2) = ok. 5,3%. Zaktualizuj przy każdej wycenie.") / 100
    erp = st.number_input("Premia za ryzyko rynku dojrzałego (%)", 0.0, 12.0, 4.23, 0.1,
                          help="Damodaran, styczeń 2026: premia rynku dojrzałego (plik ctryprem25).") / 100
    crp = st.number_input("Premia za ryzyko kraju – Polska (%)", 0.0, 8.0, 1.10, 0.05,
                          help="Damodaran, styczeń 2026, Polska (Moody's A2): 1,10% wg ratingu, 1,31% wg CDS (plik ctryprem25).") / 100
    size = st.number_input("Premia za małą skalę (%)", 0.0, 10.0, 3.0, 0.5,
                           help="Małe firmy są ryzykowniejsze niż spółki giełdowe z próby Damodarana. Zwykle 2-5 pp.") / 100
    spec = st.number_input("Premia za ryzyko specyficzne (%)", 0.0, 10.0, 1.0, 0.5,
                           help="Np. uzależnienie od jednego klienta/właściciela. Zwykle 0-5 pp.") / 100
    d_v = st.number_input("Docelowy udział długu w finansowaniu D/(D+E) (%)", 0.0, 70.0, 20.0, 5.0) / 100
    kd = st.number_input("Koszt długu przed podatkiem (%)", 0.0, 20.0, 7.5, 0.1) / 100
    tax = st.number_input("Stawka CIT (%)", 0.0, 40.0, 19.0, 1.0) / 100

    st.header("4. Pozostałe założenia")
    dlom = st.number_input("Dyskonto za brak płynności – DLOM (%)", 0.0, 50.0, 20.0, 1.0,
                           help="Zwykle 15-30% dla udziałów w firmach niepublicznych.") / 100
    mult_sek = SEKTORY[sektor][3]
    kor_def = 45.0 if rev0 < 200 else (25.0 if rev0 < 1000 else 10.0)
    w_dcf = st.number_input("Waga DCF w wartości wiodącej (%)", 0.0, 100.0, 70.0, 5.0,
                            help="Reszta to waga mnożnika. Testy na spółkach NewConnect wykazały, że mnożniki giełdowe zawyżają wartość małych firm.") / 100
    kor = st.number_input("Korekta mnożnika sektora na wielkość firmy (%)", 0.0, 80.0, kor_def, 1.0, key=f"kor_{kor_def}",
                          help="Spółki giełdowe są większe i bardziej zdywersyfikowane niż MŚP, więc ich mnożniki "
                               "zwykle zawyżają wartość małej firmy. Domyślnie 45% dla firm o przychodach poniżej 200 mln zł (kalibracja na 4 spółkach NewConnect, zweryfikuj).") / 100
    mult = mult_sek * (1 - kor)
    st.caption(f"Mnożnik sektora (Damodaran, Europa): {mult_sek:.1f}x. Po korekcie: {mult:.1f}x.")

    st.header("5. Historia i majątek (opcjonalnie)")
    rev_prev = st.number_input("Przychody rok wcześniej (mln zł, 0 = brak)", 0.0, 100000.0, 0.0, 0.5)
    kap_wl = st.number_input("Kapitał własny z bilansu (mln zł)", -1000.0, 100000.0, 0.0, 0.5,
                             help="Do metody majątkowej (NAV). Kluczowa dla firm bez dodatniego EBITDA.")
    kor_nav = st.number_input("Korekty wartości aktywów (mln zł, + lub −)", -1000.0, 1000.0, 0.0, 0.5,
                              help="Np. wartość rynkowa gruntów wyższa/niższa od księgowej, odpis na nieściągalną pożyczkę, rezerwy.")

# ---------------------------------------------------------------- koszt kapitału
beta_l, e_v, tax_s, _mult, sek_ebit, sek_ebitda, sek_n = SEKTORY[sektor]
de_sektor = (1 - e_v) / e_v
beta_u = beta_l / (1 + (1 - tax_s) * de_sektor)
de_cel = d_v / (1 - d_v) if d_v < 1 else 0
beta_relev = beta_u * (1 + (1 - tax) * de_cel)
ke = rf + beta_relev * (erp + crp) + size + spec
wacc = (1 - d_v) * ke + d_v * kd * (1 - tax)

# ---------------------------------------------------------------- wyniki
ev, pv_fcff, pv_tv, tab = dcf(rev0, g1, gT, m0, mT, tax, s2c, roicT, wacc, True)
eq_dcf = ev - dlug_netto
eq_dcf_po = eq_dcf * (1 - dlom)
ebitda = rev0 * ebitda_m
mult_ok = ebitda > 0
ev_m = {k: ebitda * v for k, v in {"niski": mult - 1, "baza": mult, "wysoki": mult + 1}.items()}
eq_m_po = {k: (v - dlug_netto) * (1 - dlom) for k, v in ev_m.items()}
nav = kap_wl + kor_nav
nav_po = nav * (1 - dlom)
has_nav = kap_wl != 0
spadek = (rev0 / rev_prev - 1) if rev_prev > 0 else None
powody = []
if ebitda_m <= 0: powody.append("EBITDA jest ujemna lub zerowa")
if m0 < 0: powody.append("marża EBIT jest ujemna")
if spadek is not None and spadek < -0.30: powody.append(f"przychody spadły o {abs(spadek)*100:.0f}% rok do roku")
slabe = bool(powody)

rng = np.random.default_rng(42)
wyniki = []
for _ in range(2000):
    e = dcf(rev0, g1 + rng.normal(0, 0.04), gT, m0, mT + rng.normal(0, 0.02), tax, s2c, roicT, wacc + rng.normal(0, 0.01))
    wyniki.append((e - dlug_netto) * (1 - dlom))
p10, p50, p90 = np.percentile(wyniki, [10, 50, 90])

pasy = []
if has_nav: pasy.append(("Metoda majątkowa (NAV)", nav_po * 0.9, nav_po * 1.1, nav_po))
pasy.append(("DCF (Monte Carlo P10–P90)", p10, p90, p50))
if mult_ok: pasy.append(("Mnożnik EV/EBITDA (±1x)", eq_m_po["niski"], eq_m_po["wysoki"], eq_m_po["baza"]))
if slabe and has_nav:
    centr, lo, hi, metoda = nav_po, nav_po * 0.9, nav_po * 1.1, "Metoda majątkowa (NAV)"
elif mult_ok:
    centr, lo, hi, metoda = w_dcf * eq_dcf_po + (1 - w_dcf) * eq_m_po["baza"], min(p10, eq_m_po["niski"]), max(p90, eq_m_po["wysoki"]), f"{w_dcf*100:.0f}% DCF + {(1-w_dcf)*100:.0f}% mnożnik"
else:
    centr, lo, hi, metoda = eq_dcf_po, p10, p90, "DCF"

st.subheader(nazwa)
fm = lambda x: f"{x:,.1f}".replace(",", " ")
st.markdown(f"""<div class="cards">
<div class="card main"><div class="l">Wartość kapitału własnego</div><div class="v">{fm(centr)} mln zł</div><div class="s">Metoda wiodąca: {metoda}</div></div>
<div class="card"><div class="l">Przedział wartości</div><div class="v">{fm(lo)} – {fm(hi)}</div><div class="s">mln zł, po dyskoncie DLOM {dlom*100:.0f}%</div></div>
<div class="card"><div class="l">Koszt kapitału (WACC)</div><div class="v">{wacc*100:.1f}%</div><div class="s">w zł, sektor: {sektor}</div></div>
<div class="card"><div class="l">Wartość przedsiębiorstwa (EV)</div><div class="v">{fm(ev)} mln zł</div><div class="s">DCF, przed odjęciem długu netto</div></div>
</div>""", unsafe_allow_html=True)

if slabe:
    st.warning("Uwaga: " + "; ".join(powody) + ". Przy takich danych DCF i mnożniki są mało wiarygodne, "
               "a wiodącą metodą powinna być wartość majątkowa (NAV)."
               + ("" if has_nav else " Wpisz kapitał własny z bilansu w sekcji 5 panelu bocznego."))
if mult_ok and eq_dcf_po > 0 and eq_m_po["baza"] > 0 and max(eq_dcf_po, eq_m_po["baza"]) / min(eq_dcf_po, eq_m_po["baza"]) > 1.8:
    st.warning(f"Duża rozbieżność między metodami: DCF {eq_dcf_po:,.1f} mln zł, mnożnik {eq_m_po['baza']:,.1f} mln zł. Sprawdź założenia wzrostu i marży oraz dobór sektora.")
if not mult_ok:
    st.info("Metoda mnożnikowa pominięta: EBITDA nie jest dodatnia.")
if eq_dcf <= 0:
    st.warning("Wartość kapitału z DCF jest ujemna lub zerowa: przy tych założeniach dług przewyższa wartość operacyjną.")

fig = go.Figure()
kol = ["#1d4e89", "#2a9d8f", "#e9a23b"]
for i, (n, l, h, m) in enumerate(pasy):
    fig.add_trace(go.Bar(y=[n], x=[h - l], base=[l], orientation="h", marker_color=kol[i % 3], name=n,
                         hovertemplate=f"{n}<br>{l:,.1f} – {h:,.1f} mln zł<extra></extra>", showlegend=False))
    fig.add_trace(go.Scatter(x=[m], y=[n], mode="markers", marker=dict(symbol="line-ns", size=26, line=dict(width=3, color="white")),
                             showlegend=False, hovertemplate=f"środek: {m:,.1f}<extra></extra>"))
fig.add_vline(x=centr, line_dash="dot", line_color="gray", annotation_text="wartość wiodąca")
fig.update_layout(height=260, margin=dict(l=10, r=10, t=30, b=10), xaxis_title="mln zł (kapitał własny po DLOM)",
                  title="Przedziały wartości wg metod")
st.plotly_chart(fig, width="stretch")

tab1, tab2, tab3, tab6, tab7, tab5, tab4 = st.tabs(["DCF", "Koszt kapitału", "Wrażliwość", "Wykres 3D", "Metoda majątkowa", "Benchmarki branży", "Założenia i zastrzeżenia"])

with tab1:
    pokaz = tab.copy()
    for c in ["Przychody", "EBIT", "NOPAT", "Reinwestycje", "FCFF"]:
        pokaz[c] = pokaz[c].map(lambda x: f"{x:,.2f}")
    pokaz["Wzrost"] = pokaz["Wzrost"].map(lambda x: f"{x*100:.1f}%")
    pokaz["Marża EBIT"] = pokaz["Marża EBIT"].map(lambda x: f"{x*100:.1f}%")
    pokaz["Czynnik dyskonta"] = pokaz["Czynnik dyskonta"].map(lambda x: f"{x:.3f}")
    st.dataframe(pokaz, hide_index=True, width='stretch')
    mosty = pd.DataFrame({
        "Pozycja": ["PV przepływów 5 lat", "PV wartości końcowej", "Wartość operacyjna (EV)",
                    "Minus dług netto", "Wartość kapitału przed DLOM", f"Minus DLOM ({dlom*100:.0f}%)",
                    "Wartość kapitału po DLOM"],
        "mln zł": [pv_fcff, pv_tv, ev, -dlug_netto, eq_dcf, -eq_dcf * dlom, eq_dcf_po]})
    mosty["mln zł"] = mosty["mln zł"].map(lambda x: f"{x:,.2f}")
    st.dataframe(mosty, hide_index=True, width='stretch')
    st.write(f"Udział wartości końcowej w EV: **{pv_tv/ev*100:.0f}%**" if ev > 0 else "")
    if ev > 0 and pv_tv / ev > 0.75:
        st.info("Wartość końcowa stanowi ponad 75% wyniku: wycena jest bardzo wrażliwa na założenia długoterminowe.")

with tab2:
    st.write(f"Sektor: **{sektor}** (Damodaran, Europa, styczeń 2026)")
    st.table(pd.DataFrame({
        "Element": ["Beta sektora (lewarowana)", "D/E sektora", "Beta nielewarowana",
                    "Beta przelewarowana na Twoją strukturę", "Koszt kapitału własnego",
                    "Koszt długu po podatku", "WACC"],
        "Wartość": [f"{beta_l:.2f}", f"{de_sektor:.2f}", f"{beta_u:.2f}", f"{beta_relev:.2f}",
                    f"{ke*100:.1f}%", f"{kd*(1-tax)*100:.1f}%", f"{wacc*100:.1f}%"]}))
    st.caption("Koszt kapitału własnego = stopa wolna od ryzyka + beta × (premia rynku + premia kraju) "
               "+ premia za małą skalę + premia specyficzna.")

with tab3:
    st.write("Wartość kapitału po DLOM (mln zł) przy różnym WACC i wzroście długoterminowym")
    waccs = [wacc + d for d in (-0.02, -0.01, 0, 0.01, 0.02)]
    gs = [max(gT + d, 0.0) for d in (-0.01, -0.005, 0, 0.005, 0.01)]
    macierz = pd.DataFrame(
        [[(dcf(rev0, g1, gg, m0, mT, tax, s2c, roicT, w) - dlug_netto) * (1 - dlom) for gg in gs] for w in waccs],
        index=[f"WACC {w*100:.1f}%" for w in waccs], columns=[f"g {gg*100:.1f}%" for gg in gs])
    st.dataframe(macierz.round(1), width='stretch')

    st.write("Scenariusze")
    sc = []
    for n, dg, dm, dw in [("Pesymistyczny", -0.05, -0.03, 0.015), ("Bazowy", 0, 0, 0), ("Optymistyczny", 0.05, 0.03, -0.01)]:
        e = dcf(rev0, g1 + dg, gT, m0, mT + dm, tax, s2c, roicT, wacc + dw)
        sc.append([n, f"{(e - dlug_netto) * (1 - dlom):,.1f}"])
    st.table(pd.DataFrame(sc, columns=["Scenariusz", "Wartość kapitału po DLOM (mln zł)"]))
    st.caption("Pesymistyczny: wzrost −5 pp, marża −3 pp, WACC +1,5 pp. Optymistyczny: wzrost +5 pp, marża +3 pp, WACC −1 pp.")

with tab6:
    tryb = st.radio("Oś wykresu", ["WACC × wzrost długoterminowy", "Wzrost w roku 1 × docelowa marża EBIT"], horizontal=True)
    if tryb.startswith("WACC"):
        xs = [max(gT + d, 0.0) for d in np.linspace(-0.01, 0.01, 9)]
        ys = [wacc + d for d in np.linspace(-0.02, 0.02, 9)]
        z = [[(dcf(rev0, g1, x, m0, mT, tax, s2c, roicT, y) - dlug_netto) * (1 - dlom) for x in xs] for y in ys]
        pt = (gT * 100, wacc * 100, eq_dcf_po); ax = ("Wzrost długoterminowy %", "WACC %")
    else:
        xs = list(np.linspace(g1 - 0.10, g1 + 0.10, 9))
        ys = list(np.linspace(mT - 0.05, mT + 0.05, 9))
        z = [[(dcf(rev0, x, gT, m0, y, tax, s2c, roicT, wacc) - dlug_netto) * (1 - dlom) for x in xs] for y in ys]
        pt = (g1 * 100, mT * 100, eq_dcf_po); ax = ("Wzrost w roku 1 %", "Docelowa marża EBIT %")
    f3 = go.Figure(go.Surface(x=[x * 100 for x in xs], y=[y * 100 for y in ys], z=z, colorscale="Viridis",
                              colorbar=dict(title="mln zł")))
    f3.add_trace(go.Scatter3d(x=[pt[0]], y=[pt[1]], z=[pt[2]], mode="markers",
                              marker=dict(size=7, color="red"), name="Twoje założenia"))
    f3.update_layout(height=600, margin=dict(l=0, r=0, t=10, b=0),
                     scene=dict(xaxis_title=ax[0], yaxis_title=ax[1], zaxis_title="Wartość kapitału, mln zł"))
    st.plotly_chart(f3, width="stretch")
    st.caption("Obracaj wykres myszą lub palcem. Czerwona kropka to Twoje założenia. Im bardziej stroma powierzchnia, "
               "tym bardziej wynik zależy od danego założenia.")

with tab7:
    st.table(pd.DataFrame({"Pozycja": ["Kapitał własny z bilansu", "Korekty wartości aktywów", "Wartość aktywów netto (NAV)",
                                       f"Dyskonto DLOM ({dlom*100:.0f}%)", "NAV po DLOM"],
                           "mln zł": [f"{kap_wl:,.2f}", f"{kor_nav:,.2f}", f"{nav:,.2f}", f"{-nav*dlom:,.2f}", f"{nav_po:,.2f}"]}))
    if not has_nav:
        st.info("Wpisz kapitał własny z bilansu w sekcji 5 panelu bocznego, aby użyć tej metody.")
    st.caption("Metoda majątkowa jest właściwa dla spółek bez dodatniego EBITDA, holdingów, spółek nieruchomościowych "
               "i firm w likwidacji. Dla firm z trwałą rentownością zwykle zaniża wartość, bo pomija wartość biznesu.")

with tab5:
    st.write(f"Sektor **{sektor}** ({sek_n} firm giełdowych w Europie) a Twoja firma")
    st.table(pd.DataFrame({
        "Wskaźnik": ["Marża EBITDA", "Marża EBIT", "EV/EBITDA"],
        "Sektor (Damodaran)": [f"{sek_ebitda*100:.1f}%", f"{sek_ebit*100:.1f}%", f"{_mult:.1f}x"],
        "Twoja firma": [f"{ebitda_m*100:.1f}%", f"{m0*100:.1f}%", f"{mult:.1f}x (po korekcie)"]}))
    if mT > sek_ebit * 1.3:
        st.warning(f"Docelowa marża EBIT ({mT*100:.1f}%) jest znacznie wyższa niż mediana sektora ({sek_ebit*100:.1f}%). "
                   "Upewnij się, że masz do tego podstawy.")
    st.write("Wszystkie sektory")
    wszystkie = pd.DataFrame(
        [[k, v[6], v[3], v[5] * 100, v[4] * 100, v[0]] for k, v in SEKTORY.items()],
        columns=["Sektor", "Liczba firm", "EV/EBITDA", "Marża EBITDA %", "Marża EBIT %", "Beta"]).round(2)
    st.dataframe(wszystkie, hide_index=True, width='stretch')

with tab4:
    st.markdown("""
**Co oblicza aplikacja**
- DCF na bazie wolnych przepływów dla firmy (FCFF) z 5-letnią prognozą i wartością końcową.
- Wartość metodą mnożnika EV/EBITDA (mnożnik sektora Damodarana z korektą na wielkość).
- Wartość majątkową (NAV) z kapitału własnego i korekt. Przy ujemnej EBITDA lub spadku przychodów o ponad 30% to metoda wiodąca.
- Dyskonto za brak płynności (DLOM) stosowane do wartości kapitału własnego.
- Rozkład wyników (Monte Carlo): losowane są wzrost, marża i WACC wokół wartości bazowych.

**Czego jeszcze nie ma (kolejne etapy)**
- Metoda VC i cap table dla startupów, pobieranie danych z KRS/RDF, wskaźnik przychody/kapitał z danych branżowych.
- Korekta na kontrolę i udziały mniejszościowe.

**Zastrzeżenia**
- Narzędzie edukacyjne. Nie jest rekomendacją inwestycyjną, doradztwem ani wyceną biegłego rewidenta/rzeczoznawcy.
- Stopa wolna od ryzyka zależy od bieżącej rentowności obligacji - zaktualizuj ją przy każdej wycenie. Korekta mnożnika na wielkość (15%) jest założeniem roboczym.
- Beta i struktura kapitału pochodzą ze spółek giełdowych Europy; małe firmy niepubliczne mogą się od nich istotnie różnić.
- Źródło danych branżowych: Aswath Damodaran, NYU Stern (pages.stern.nyu.edu/~adamodar).
""")

wynik = pd.DataFrame({"Metoda": ["DCF po DLOM", "DCF P10", "DCF P90", "EV/EBITDA po DLOM", "NAV po DLOM", "Wartość wiodąca"],
                      "mln zł": [eq_dcf_po, p10, p90, eq_m_po["baza"] if mult_ok else None, nav_po, centr]})
st.download_button("Pobierz wyniki (CSV)", wynik.to_csv(index=False).encode("utf-8"),
                   file_name="wycena.csv", mime="text/csv")
