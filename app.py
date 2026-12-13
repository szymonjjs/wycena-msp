# -*- coding: utf-8 -*-
"""
Wycena spółek niepublicznych (polskie MŚP) - wersja MVP
Dane branżowe: Prof. Aswath Damodaran (NYU Stern), plik "Cost of Capital by Sector - Europe",
aktualizacja 2026-01-05. Dane wolno używać z podaniem źródła; przed użyciem komercyjnym
sprawdź aktualne warunki na pages.stern.nyu.edu/~adamodar.
Narzędzie edukacyjne - nie jest rekomendacją inwestycyjną ani wyceną w rozumieniu przepisów.
"""
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

# nazwa sektora: (beta lewarowana, E/(D+E), stopa podatku) - Damodaran, Europa, styczeń 2026
SEKTORY = {
    'Advertising': (0.917, 0.654, 0.145),
    'Aerospace/Defense': (1.258, 0.922, 0.127),
    'Air Transport': (1.132, 0.596, 0.204),
    'Apparel': (0.832, 0.863, 0.176),
    'Auto & Truck': (1.521, 0.408, 0.092),
    'Auto Parts': (1.094, 0.557, 0.144),
    'Bank (Money Center)': (1.076, 0.257, 0.217),
    'Banks (Regional)': (0.387, 0.267, 0.178),
    'Beverage (Alcoholic)': (0.609, 0.627, 0.147),
    'Beverage (Soft)': (0.418, 0.763, 0.173),
    'Broadcasting': (0.965, 0.734, 0.223),
    'Brokerage & Investment Banking': (0.73, 0.572, 0.19),
    'Building Materials': (1.029, 0.848, 0.154),
    'Business & Consumer Services': (0.844, 0.764, 0.172),
    'Cable TV': (2.643, 0.208, 0.0),
    'Chemical (Basic)': (0.743, 0.551, 0.091),
    'Chemical (Diversified)': (1.471, 0.613, 0.136),
    'Chemical (Specialty)': (1.13, 0.822, 0.13),
    'Coal & Related Energy': (0.664, 0.894, 0.075),
    'Computer Services': (0.938, 0.866, 0.159),
    'Computers/Peripherals': (1.115, 0.925, 0.105),
    'Construction Supplies': (1.033, 0.723, 0.193),
    'Diversified': (0.991, 0.75, 0.162),
    'Drugs (Biotechnology)': (1.178, 0.885, 0.027),
    'Drugs (Pharmaceutical)': (1.174, 0.863, 0.078),
    'Education': (0.533, 0.829, 0.159),
    'Electrical Equipment': (1.09, 0.9, 0.105),
    'Electronics (Consumer & Office)': (1.269, 0.943, 0.173),
    'Electronics (General)': (1.098, 0.885, 0.104),
    'Engineering/Construction': (0.929, 0.671, 0.168),
    'Entertainment': (0.73, 0.897, 0.05),
    'Environmental & Waste Services': (1.057, 0.615, 0.149),
    'Farming/Agriculture': (0.487, 0.508, 0.174),
    'Financial Svcs. (Non-bank & Insurance)': (1.019, 0.249, 0.145),
    'Food Processing': (0.465, 0.74, 0.135),
    'Food Wholesalers': (0.614, 0.475, 0.159),
    'Furn/Home Furnishings': (0.681, 0.436, 0.178),
    'Green & Renewable Energy': (0.718, 0.537, 0.098),
    'Healthcare Products': (1.256, 0.841, 0.092),
    'Healthcare Support Services': (0.843, 0.658, 0.139),
    'Heathcare Information and Technology': (1.186, 0.843, 0.083),
    'Homebuilding': (1.467, 0.815, 0.176),
    'Hospitals/Healthcare Facilities': (0.706, 0.341, 0.224),
    'Hotel/Gaming': (0.922, 0.72, 0.161),
    'Household Products': (0.767, 0.874, 0.147),
    'Information Services': (0.825, 0.388, 0.195),
    'Insurance (General)': (0.773, 0.763, 0.206),
    'Insurance (Life)': (0.802, 0.524, 0.188),
    'Insurance (Prop/Cas.)': (0.564, 0.849, 0.2),
    'Investments & Asset Management': (0.783, 0.59, 0.075),
    'Machinery': (1.117, 0.898, 0.155),
    'Metals & Mining': (1.118, 0.766, 0.07),
    'Office Equipment & Services': (0.608, 0.765, 0.123),
    'Oil/Gas (Integrated)': (0.433, 0.838, 0.403),
    'Oil/Gas (Production and Exploration)': (0.951, 0.536, 0.106),
    'Oil/Gas Distribution': (0.67, 0.594, 0.084),
    'Oilfield Svcs/Equip.': (0.902, 0.714, 0.117),
    'Packaging & Container': (0.769, 0.613, 0.147),
    'Paper/Forest Products': (0.672, 0.717, 0.104),
    'Power': (0.617, 0.624, 0.223),
    'Precious Metals': (0.974, 0.923, 0.067),
    'Publishing & Newspapers': (0.756, 0.563, 0.134),
    'R.E.I.T.': (0.596, 0.57, 0.117),
    'Real Estate (Development)': (0.544, 0.556, 0.147),
    'Real Estate (General/Diversified)': (0.578, 0.519, 0.124),
    'Real Estate (Operations & Services)': (0.663, 0.414, 0.134),
    'Recreation': (1.017, 0.793, 0.156),
    'Reinsurance': (1.174, 0.87, 0.238),
    'Restaurant/Dining': (0.711, 0.719, 0.127),
    'Retail (Automotive)': (1.043, 0.72, 0.124),
    'Retail (Building Supply)': (1.206, 0.616, 0.205),
    'Retail (Distributors)': (0.887, 0.636, 0.164),
    'Retail (General)': (0.976, 0.766, 0.135),
    'Retail (Grocery and Food)': (0.98, 0.653, 0.235),
    'Retail (REITs)': (0.617, 0.465, 0.144),
    'Retail (Special Lines)': (1.155, 0.837, 0.143),
    'Rubber& Tires': (0.807, 0.665, 0.219),
    'Semiconductor': (1.322, 0.836, 0.064),
    'Semiconductor Equip': (1.677, 0.985, 0.138),
    'Shipbuilding & Marine': (0.884, 0.682, 0.078),
    'Shoe': (1.212, 0.815, 0.1),
    'Software (Entertainment)': (1.07, 0.912, 0.083),
    'Software (Internet)': (0.838, 0.678, 0.134),
    'Software (System & Application)': (0.957, 0.937, 0.094),
    'Steel': (0.906, 0.709, 0.14),
    'Telecom (Wireless)': (0.611, 0.49, 0.182),
    'Telecom. Equipment': (0.739, 0.876, 0.09),
    'Telecom. Services': (0.729, 0.522, 0.182),
    'Tobacco': (0.19, 0.719, 0.211),
    'Transportation': (0.778, 0.565, 0.182),
    'Transportation (Railroads)': (0.663, 0.708, 0.127),
    'Trucking': (0.96, 0.567, 0.186),
    'Utility (General)': (0.637, 0.521, 0.209),
    'Utility (Water)': (0.863, 0.425, 0.182),
}

st.set_page_config(page_title="Wycena spółek niepublicznych (MŚP)", layout="wide")
st.title("Wycena spółki niepublicznej (polskie MŚP)")
st.caption("Metody: DCF (FCFF) z dyskontem za brak płynności oraz mnożnik EV/EBITDA. "
           "Wynik to przedział wartości, a nie jedna liczba. Narzędzie edukacyjne, nie rekomendacja.")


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
    sektor = st.selectbox("Sektor (klasyfikacja Damodarana)", sorted(SEKTORY.keys()),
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
    rf = st.number_input("Stopa wolna od ryzyka w zł (%)", 0.0, 12.0, 5.1, 0.1,
                         help="Rentowność 10-letnich obligacji Polski ok. 6,0% (11.12.2026) minus ok. 0,9 pp "
                              "spreadu za ryzyko kraju. Zaktualizuj przy każdej wycenie.") / 100
    erp = st.number_input("Premia za ryzyko rynku dojrzałego (%)", 0.0, 12.0, 4.46, 0.1,
                          help="Damodaran, styczeń 2026, rynek USA (plik wacc25).") / 100
    crp = st.number_input("Premia za ryzyko kraju – Polska (%)", 0.0, 8.0, 1.4, 0.1,
                          help="WARTOŚĆ ORIENTACYJNA. Sprawdź w pliku Damodarana 'Country Default Spreads and Risk Premiums'.") / 100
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
    mult = st.number_input("Mnożnik EV/EBITDA dla porównywalnych firm", 1.0, 40.0, 6.5, 0.5,
                           help="Wpisz własny (z transakcji lub spółek giełdowych). Pomoc: plik Damodarana "
                                "'EV/EBITDA by sector – Europe' (kolejny etap rozwoju aplikacji).")

# ---------------------------------------------------------------- koszt kapitału
beta_l, e_v, tax_s = SEKTORY[sektor]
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
ev_m = {k: ebitda * v for k, v in {"niski": mult - 1, "baza": mult, "wysoki": mult + 1}.items()}
eq_m_po = {k: (v - dlug_netto) * (1 - dlom) for k, v in ev_m.items()}

# Monte Carlo
rng = np.random.default_rng(42)
wyniki = []
for _ in range(2000):
    w = wacc + rng.normal(0, 0.01)
    e = dcf(rev0, g1 + rng.normal(0, 0.04), gT, m0, mT + rng.normal(0, 0.02), tax, s2c, roicT, w)
    wyniki.append((e - dlug_netto) * (1 - dlom))
p10, p50, p90 = np.percentile(wyniki, [10, 50, 90])

st.subheader(f"Wynik: {nazwa}")
c1, c2, c3, c4 = st.columns(4)
c1.metric("WACC (w zł)", f"{wacc*100:.1f}%")
c2.metric("Wartość kapitału – DCF (po DLOM)", f"{eq_dcf_po:,.1f} mln zł")
c3.metric("Wartość kapitału – mnożnik (po DLOM)", f"{eq_m_po['baza']:,.1f} mln zł")
c4.metric("Przedział DCF (P10–P90)", f"{p10:,.1f} – {p90:,.1f}")

if eq_dcf <= 0:
    st.warning("Wartość kapitału z DCF jest ujemna lub zerowa: przy tych założeniach dług przewyższa wartość operacyjną.")

# wykres
fig, ax = plt.subplots(figsize=(9, 2.8))
pasy = [("DCF (Monte Carlo P10–P90)", p10, p90, p50),
        ("EV/EBITDA (mnożnik ±1x)", eq_m_po["niski"], eq_m_po["wysoki"], eq_m_po["baza"])]
for i, (n, lo, hi, mid) in enumerate(pasy):
    ax.barh(i, hi - lo, left=lo, height=0.45, color="#4C78A8")
    ax.plot([mid, mid], [i - 0.3, i + 0.3], color="black", lw=2)
ax.set_yticks(range(len(pasy)))
ax.set_yticklabels([p[0] for p in pasy])
ax.set_xlabel("Wartość kapitału własnego po DLOM (mln zł)")
ax.set_title("Przedziały wartości (czarna kreska = wartość środkowa)")
ax.grid(axis="x", alpha=0.3)
st.pyplot(fig)

tab1, tab2, tab3, tab4 = st.tabs(["DCF", "Koszt kapitału", "Wrażliwość", "Założenia i zastrzeżenia"])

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

with tab4:
    st.markdown("""
**Co oblicza aplikacja**
- DCF na bazie wolnych przepływów dla firmy (FCFF) z 5-letnią prognozą i wartością końcową.
- Wartość metodą mnożnika EV/EBITDA (mnożnik wpisujesz sam).
- Dyskonto za brak płynności (DLOM) stosowane do wartości kapitału własnego.
- Rozkład wyników (Monte Carlo): losowane są wzrost, marża i WACC wokół wartości bazowych.

**Czego jeszcze nie ma (kolejne etapy)**
- Mnożniki branżowe z plików Damodarana, metoda VC i cap table dla startupów, pobieranie danych z KRS/RDF.
- Korekta na kontrolę i udziały mniejszościowe.

**Zastrzeżenia**
- Narzędzie edukacyjne. Nie jest rekomendacją inwestycyjną, doradztwem ani wyceną biegłego rewidenta/rzeczoznawcy.
- Premia za ryzyko kraju i stopa wolna od ryzyka są wartościami orientacyjnymi - zaktualizuj je.
- Beta i struktura kapitału pochodzą ze spółek giełdowych Europy; małe firmy niepubliczne mogą się od nich istotnie różnić.
- Źródło danych branżowych: Aswath Damodaran, NYU Stern (pages.stern.nyu.edu/~adamodar).
""")

wynik = pd.DataFrame({"Metoda": ["DCF po DLOM", "DCF P10", "DCF P90", "EV/EBITDA po DLOM"],
                      "mln zł": [eq_dcf_po, p10, p90, eq_m_po["baza"]]})
st.download_button("Pobierz wyniki (CSV)", wynik.to_csv(index=False).encode("utf-8"),
                   file_name="wycena.csv", mime="text/csv")
