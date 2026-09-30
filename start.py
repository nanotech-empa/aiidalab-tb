import ipywidgets as ipw


def get_start_widget(appbase, jupbase):  # noqa: ARG001
    return ipw.HTML(
        f"""
        <style>
            .tb-launcher {{
                color: #1f2933;
                max-width: 760px;
                margin: 0 auto;
                padding: 12px 6px 20px;
                font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
            }}
            .tb-launcher h1 {{
                font-size: 26px;
                font-weight: 650;
                margin: 0 0 16px;
            }}
            .tb-card {{
                display: grid;
                grid-template-columns: 58px minmax(0, 1fr);
                gap: 12px;
                padding: 14px;
                min-height: 90px;
                border: 1px solid #d8dee6;
                border-radius: 7px;
                background: #ffffff;
                color: inherit;
                text-decoration: none;
                box-sizing: border-box;
            }}
            .tb-card:hover,
            .tb-card:focus {{
                background: #f4f8fb;
                border-color: #98b7cc;
                color: inherit;
                text-decoration: none;
            }}
            .tb-icon {{
                width: 48px;
                height: 48px;
                color: #0c7bb3;
            }}
            .tb-icon svg {{
                width: 48px;
                height: 48px;
                fill: none;
                stroke: currentColor;
                stroke-width: 4;
                stroke-linecap: round;
                stroke-linejoin: round;
            }}
            .tb-title {{
                display: block;
                font-size: 16px;
                font-weight: 650;
                margin-bottom: 4px;
            }}
            .tb-description {{
                display: block;
                font-size: 13px;
                line-height: 1.35;
                color: #5b6673;
            }}
        </style>
        <div class="tb-launcher">
            <h1>PythTB tight-binding</h1>
            <a class="tb-card" href="{appbase}/tb.ipynb" target="_blank">
                <span class="tb-icon">
                    <svg viewBox="0 0 64 64" aria-hidden="true">
                        <circle cx="15" cy="38" r="5" />
                        <circle cx="28" cy="24" r="5" />
                        <circle cx="43" cy="24" r="5" />
                        <circle cx="51" cy="39" r="5" />
                        <path d="M19 35l6-7M33 24h5M46 28l3 7" />
                        <path d="M10 52h44M12 52c8-20 15-20 22-5s11 10 18-14" />
                    </svg>
                </span>
                <span>
                    <span class="tb-title">Nanographene model builder</span>
                    <span class="tb-description">Upload or select a structure, build a pi-only tight-binding model, and inspect levels, bands, spin density, and orbitals.</span>
                </span>
            </a>
        </div>
        """
    )
