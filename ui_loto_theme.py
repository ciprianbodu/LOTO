"""Shared shell and responsive recommendation styles for the local NiceGUI app."""

LOTO_CSS = """
    body.body--dark {
        --q-primary: #76b8ff;
        --q-positive: #48d5b2;
        --q-dark: #152132;
        --q-dark-page: #0c1421;
        --loto-muted: #a9bad0;
        --loto-line: #2b3c52;
        color: #eef4fc;
    }
    body.body--dark .nicegui-content { padding: 0; gap: 0; }
    body.body--dark .loto-header {
        background: #101d2e; color: #f3f8ff; border-bottom: 1px solid var(--loto-line);
        min-height: 60px; padding-block: 10px;
    }
    .loto-brand { letter-spacing: -.025em; font-weight: 650; }
    .loto-header .q-btn { color: #83d9cd !important; }
    .loto-header a { padding: 7px 10px; border-radius: 6px; font-size: .86rem; }
    .loto-header a:hover { background: #233750; }
    .loto-header .text-caption { color: #c4d2e4; }
    .loto-drawer { background: #111d2c; gap: 14px; }
    .loto-drawer-title { color: #d3e2f5; font-size: 1rem; }
    .loto-drawer-title i { color: var(--q-primary); }
    .loto-source { padding: 8px 10px; background: #19293c; border-radius: 8px; }
    .loto-source .text-caption { color: #acc4dd; font-variant-numeric: tabular-nums; }
    .loto-source > .text-caption { color: #98e3cf; }
    .loto-drawer .q-uploader { box-shadow: none; border: 1px solid var(--loto-line); }
    .loto-drawer .q-uploader__header { background: #203750; }
    .loto-drawer .q-uploader__title { white-space: normal; font-size: .85rem; }
    .loto-main { max-width: 1330px; margin: auto; padding: 20px 26px; gap: 12px; }
    .loto-ready { color: #8edbc9; display: flex; align-items: center; gap: 8px; }
    .loto-ready:before { content: ''; width: 7px; height: 7px; background: currentColor; border-radius: 50%; }
    .loto-main :is([id], .q-expansion-item), .lr-budget-controls { scroll-margin-top: 76px; }
    .loto-main > .q-card, .loto-main > .q-expansion-item {
        background: #152132; border: 1px solid var(--loto-line); border-radius: 14px; box-shadow: none;
    }
    .loto-main .q-item { border-radius: 10px; }
    .loto-main .q-field--outlined .q-field__control, .loto-drawer .q-btn, .loto-main .q-btn { border-radius: 8px; }
    .loto-main .q-btn--standard.bg-positive, .loto-main .q-btn--standard.bg-primary,
    .loto-drawer .q-btn--standard.bg-positive, .loto-drawer .q-btn--standard.bg-primary,
    .loto-settings-menu .q-btn.bg-primary { color: #091c2a !important; }
    .loto-main .lr-recommendation-form { padding: 22px; gap: 16px; }
    .lr-form-title { font-size: 1.36rem; font-weight: 650; letter-spacing: -.02em; }
    .lr-date, .lr-metric {
        background: #20344c; color: #b7d9ff; border-radius: 7px; font-weight: 550;
        padding: 5px 10px; font-size: .84rem; font-variant-numeric: tabular-nums;
    }
    .lr-select-row { display: grid; width: 100%; grid-template-columns: minmax(12rem, 1fr) auto; gap: 12px; align-items: center; }
    .lr-auto-mode { border-radius: 8px; padding: 2px 10px 2px 2px; background: #20344c; color: #c0dcfd; font-weight: 600; }
    .lr-budget-controls { display: grid; align-items: center; gap: 0 20px; grid-template-columns: minmax(9rem, 1fr) minmax(9rem, 2fr); }
    .lr-budget-controls .q-field { grid-row: 1/3; margin-top: 0; }
    .lr-budget-controls .q-slider { margin: 0; }
    .lr-budget-controls .lr-limits { margin-top: -6px; color: var(--loto-muted); }
    .lr-budget-controls .lr-presets { grid-column: 1/-1; margin-top: 6px; gap: 6px; }
    .lr-presets .q-btn { flex: 1; background: #1d3046; color: #d9e8fc !important; font-size: .84rem; min-height: 34px; }
    .lr-presets .q-btn[aria-pressed=true] { box-shadow: inset 0 0 0 1px #58c6b0; background: #173a3e; color: #9af0d7 !important; }
    .lr-form-hint, .lr-recommendation-form .text-caption { color: var(--loto-muted); }
    .lr-form-hint { line-height: 1.45; font-size: .9rem; }
    .lr-preview { border: 1px solid var(--loto-line); border-radius: 10px; overflow: hidden; background: #101c2c; }
    .lr-preview > * + * { border-top: 1px solid var(--loto-line); }
    .lr-game-name { font-weight: 600; background: #203049; padding: 6px 14px; }
    .lr-option { display: grid; grid-template-columns: 2.2rem 1fr auto; align-items: center; padding: 12px 14px; gap: 10px; }
    .lr-option > i { color: #89bffa; background: #20344c; padding: 7px; border-radius: 8px; font-size: 1.25rem; }
    .lr-option-title { font-weight: 600; font-size: .98rem; }
    .lr-amount { font-size: 1.06rem; font-weight: 700; font-variant-numeric: tabular-nums; color: #81ebd1; }
    .lr-over .lr-amount, .lr-over .lr-balance { color: #ffce86; }
    .lr-balance { color: var(--loto-muted); font-size: .8rem; }
    .lr-details { color: #b7cde4; }
    .lr-details > summary { cursor: pointer; min-height: 36px; line-height: 36px; }
    .lr-details > summary::after {
        content: ""; float: right; width: 8px; height: 8px; margin: 12px 10px 0;
        border: solid currentColor; border-width: 0 2px 2px 0; transform: rotate(45deg);
    }
    .lr-details[open] > summary::after { transform: rotate(225deg); margin-top: 16px; }
    .lr-price-list { max-width: 28rem; border: 1px solid #334964; border-radius: 14px; }
    .lr-price-item { background: #20344c; min-height: 44px; padding: 8px 12px; }
    .lr-price-item .q-btn__content { gap: 5px; font-size: .87rem; }
    .lr-price-item .q-btn__content > :first-child { color: #e2ecfa; }
    .lr-open-prices { font-size: .85rem; padding: 4px; }
    .lr-details > summary > * { display: inline; padding-left: 4px; font-weight: 500; }
    .lr-details > :not(summary) { margin-top: 8px; }
    .lr-saved .lr-copy { padding: 6px 10px; font-size: .86rem; }
    .lr-more { color: #c3d5eb; font-size: .9rem; }
    .lr-more > .q-expansion-item__container > .q-item { padding: 6px 8px; min-height: 40px; }
    .lr-generate { font-weight: 650; min-height: 46px; padding-inline: 20px; }
    .lr-saved { margin-top: 4px; padding-top: 18px; border-top: 1px solid var(--loto-line); }
    .lr-saved:empty { display: none; }
    .lr-result { border-top: 1px solid var(--loto-line); padding-top: 14px; gap: 8px; }
    .lr-result .lr-simple-slip { background: #101c2c; border-color: var(--loto-line); border-radius: 10px; }
    .lr-simple-row .lr-joker { color: #ffd491; text-align: center; font-weight: 650; line-height: 1.25; font-size: .84rem; }
    .lr-result .lr-pool-ball.lr-joker { background: #523c22; color: #ffe2af; border-color: #966c34; }
    .wf-balance {
        --wf-panel: #101c2c; --wf-tile: #192b40;
        background: var(--wf-panel); color: #edf4ff; border: 1px solid #354c65;
        border-radius: 14px; padding: 18px; font-variant-numeric: tabular-nums; scroll-margin-top: 76px;
    }
    .wf-kicker, .wf-highlight { color: #80dfca; font-size: .89rem; font-weight: 600; }
    .wf-title { font-weight: 650; font-size: 1.28rem; letter-spacing: -.02em; }
    .wf-status { color: #dfebfb; font-weight: 500; }
    .wf-muted { color: #b6c7d9; font-size: .86rem; line-height: 1.5; }
    .wf-metrics { display: grid; width: 100%; gap: 10px; grid-template-columns: repeat(3,minmax(0,1fr)); }
    .wf-metric { background: var(--wf-tile); padding: 12px 14px; border-radius: 10px; }
    .wf-value { font-weight: 650; font-size: clamp(1.05rem,2vw,1.52rem); overflow-wrap: anywhere; }
    .wf-positive { color: #81ebd1; }
    .wf-negative { color: #ffad9e; }
    .wf-note { color: #ffce86; }
    .wf-sort { width: 13.5rem; }
    .wf-toggle { max-width: 100%; flex-wrap: wrap; }
    .wf-toggle .q-btn { font-size: .85rem; padding: 6px 12px; }
    .wf-breakdown .q-table td { font-size: .87rem; }
    .wf-more { white-space: normal; max-width: 22rem; }
    .wf-more summary { cursor: pointer; color: #a7d4ff; font-weight: 650; padding: 6px 0; }
    .wf-more[open] { padding-bottom: 10px; }
    .wf-more > div { margin-block: 4px; font-size: .82rem; }
    .loto-main a.wf-jump {
        padding: 6px 12px; border-radius: 8px; border: 1px solid #43796f;
        background: #173a3e; color: #9af0d7; text-decoration: none; font-weight: 600;
    }
    .loto-main a.wf-jump:hover { background: #205051; }
    @media (max-width: 760px) {
        .wf-metrics { grid-template-columns: 1fr; gap: 5px; }
        .wf-metric { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
                     gap: 4px; padding: 9px 10px; }
        .wf-balance { padding: 12px; }
        .wf-sort { width: 100%; }
        .wf-more { text-align: right; min-width: 0; overflow-wrap: anywhere; }
        .wf-more[open] { text-align: left; }
        .wf-breakdown .q-table__bottom { padding-inline: 5px; gap: 4px; }
    }
    @media (max-width: 1023.98px) {
        .loto-main { padding: 14px; }
        .loto-drawer { max-width: 90vw; }
    }
    @media (max-width: 599.98px) {
        .loto-brand { font-size: 1.05rem; }
        .loto-main { gap: 9px; margin: 0; }
        body.body--dark .loto-main { padding: 10px !important; }
        body.body--dark .loto-main .lr-recommendation-form { padding: 14px !important; gap: 12px; }
        .lr-form-title { font-size: 1.12rem; }
        .lr-date { padding: 4px 6px; font-size: .76rem; }
        .lr-select-row { grid-template-columns: minmax(0, 1fr) auto; gap: 8px; }
        .lr-budget-controls { grid-template-columns: 7.6rem minmax(0,1fr); gap: 0 12px; }
        .lr-budget-controls .q-slider { width: calc(100% - 16px) !important; margin-inline: 8px; }
        .lr-budget-controls .lr-presets { display: grid; grid-template-columns: repeat(3,minmax(0,1fr)); }
        .lr-budget-controls .lr-presets .q-btn { min-height: 36px; }
        .lr-open-prices .q-icon { display: none; }
        .lr-option { grid-template-columns: 1fr auto; padding: 10px; gap: 6px; }
        .lr-option > i { display: none; }
        .lr-option-title, .lr-amount { font-size: .94rem; }
        .lr-balance { max-width: 8rem; }
        .lr-more, .lr-form-hint { font-size: .85rem; }
        .lr-result .lr-simple-slip { padding: 10px !important; }
        .lr-simple-row .lr-joker { font-size: .75rem; }
        .lr-generate { width: 100%; }
    }
"""
