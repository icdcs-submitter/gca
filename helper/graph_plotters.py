import plotly.express as px
import plotly.graph_objects as go
from sklearn.linear_model import LinearRegression
from IPython.display import display, Markdown
import pandas as pd
import numpy as np
from helper.results import Results


class GraphPlotter:
    def __init__(self, n_cores, workload, graph=True):
        self.n_cores = n_cores
        self.workload = workload
        self.graph = graph

    def graph_training_data(self, df):
        if not self.graph:
            return

        display(Markdown(f"**Training data size for {self.n_cores} cores:** {len(df)}"))

        if len(df) == 0:
            display(Markdown(f"No training data available for {self.n_cores} cores."))
            raise ("Hi")

        px.line(
            df.sort_values(by="size_gib"),
            x="size_gib",
            y="benchmark_time",
            color="configuration_arr",
            title=f"Training Data for {self.workload} with {self.n_cores} cores",
            labels={
                "size_gib": "Size (GiB)",
                "benchmark_time": "Benchmark Time (s)",
                "configuration_arr": "Configuration",
            },
            markers=True,
        ).show()

    def graph_feature_engineered_df(self, df):
        if not self.graph:
            return

        x_columns = df.columns.tolist()
        x_columns.remove("benchmark_time")

        if len(x_columns) == 1:
            px.scatter(
                df.sort_values(by=x_columns[0]),
                x=x_columns[0],
                y="benchmark_time",
                title=f"Feature Engineered Training Data for {self.workload} with {self.n_cores} cores",
                labels={
                    x_columns[0]: x_columns[0],
                    "benchmark_time": "Benchmark Time (s)",
                    "configuration_arr": "Configuration",
                },
                trendline="ols",
            ).show()
        elif len(x_columns) == 2:
            go.Figure(
                data=[
                    go.Scatter3d(
                        x=df[x_columns[0]],
                        y=df[x_columns[1]],
                        z=df["benchmark_time"],
                        mode="markers",
                    )
                ]
            ).add_trace(
                go.Scatter3d(
                    x=df[x_columns[0]],
                    y=df[x_columns[1]],
                    z=LinearRegression(positive=True)
                    .fit(df[x_columns], df["benchmark_time"])
                    .predict(df[x_columns]),
                    mode="lines",
                    name="Trendline",
                )
            ).update_layout(
                title=f"Feature Engineered Training Data for {self.workload} with {self.n_cores} cores",
                scene=dict(
                    xaxis_title=x_columns[0],
                    yaxis_title=x_columns[1],
                    zaxis_title="Benchmark Time (s)",
                ),
            ).show()
        else:
            print("More than 1 feature, skipping plot.")

    def graph_test_df(self, df):
        if not self.graph:
            return

        fig = px.line(
            df,
            x="size_gib",
            y="benchmark_time",
            color="reconstructed_n_gpus",
            markers=True,
            title=f"Test Data for {self.workload} with {self.n_cores} cores",
            labels={
                "size_gib": "Size (GiB)",
                "benchmark_time": "Benchmark Time (s)",
                "reconstructed_n_gpus": "Reconstructed # GPUs",
            },
        )

        for cfg in df["reconstructed_n_gpus"].unique():
            sub = df[df["reconstructed_n_gpus"] == cfg]
            fig.add_trace(
                go.Scatter(
                    x=sub["size_gib"],
                    y=sub["predicted"],
                    mode="lines+markers",
                    name=f"Predicted ({cfg})",
                    line=dict(dash="dash"),
                    marker=dict(symbol="x", size=8),
                )
            )

        (
            fig.update_layout(
                legend_title_text="Reconstructed # GPUs",
                width=900,
                height=500,
                margin=dict(t=60, b=120),
            )
            .update_xaxes(tickangle=45)
            .show()
        )

    def graph_errors(self, df):
        if not self.graph:
            return


def graph_results(
    all_results: dict[str, Results], facet_height: int = 100
) -> go.Figure:
    """
    Graphs the results of the experiments

    :param all_results: Dictionary containing the results of all experiments
    :param facet_height: Height of each facet in the plot
    :return: Plotly Figure object containing the graph
    """
    records = []
    for model_name, result in all_results.items():
        for workload, cores_dict in result.test_df.items():
            for n_cores, point_dict in cores_dict.items():
                if not point_dict:
                    continue
                for point_type, df in point_dict.items():
                    if df is None or df.empty:
                        continue
                    records.append(
                        df.assign(
                            model=model_name,
                            workload=workload,
                            n_cores=n_cores,
                            point_type=point_type,
                        )
                    )
    if not records:
        print("No test results to plot.")
        return

    whole_df = pd.concat(records, ignore_index=True)
    model_names = list(all_results.keys())
    workloads_order = sorted(whole_df["workload"].unique())
    point_types_order = ["homogeneous", "heterogeneous"]

    palette = px.colors.qualitative.D3 + px.colors.qualitative.Safe
    color_map = {
        name: palette[idx % len(palette)] for idx, name in enumerate(model_names)
    }

    stats = (
        whole_df.groupby(["point_type", "workload", "model"], observed=True)
        .apply(
            lambda g: pd.Series(
                {
                    "max_error": g["error"].max(),
                    "min_error": g["error"].min(),
                    "mean_error": g["error"].mean(),
                }
            )
        )
        .reset_index()
    )

    font_family = "Times New Roman"
    base_font_size = 12

    fig = px.box(
        whole_df,
        y="model",
        x="error",
        color="model",
        facet_row="workload",
        facet_col="point_type",
        category_orders={
            "model": model_names,
            "workload": workloads_order,
            "point_type": point_types_order,
        },
        color_discrete_map=color_map,
        points="suspectedoutliers",
        custom_data=["workload", "point_type"],
    )

    fig.update_layout(boxmode="group", boxgap=0.25, boxgroupgap=0.35)

    axis_lookup = {}
    for trace in fig.data:
        cd = getattr(trace, "customdata", None)
        if cd is None or len(cd) == 0:
            continue
        wl_raw, pt_raw = cd[0]
        workload = str(np.asarray(wl_raw).flatten()[0])
        ptype = str(np.asarray(pt_raw).flatten()[0])
        axis_lookup[(ptype, workload)] = (trace.xaxis, trace.yaxis)

    def to_title(text):
        match text:
            case str() as ft if "homogeneous" in ft.lower():
                return "Homogeneous"
            case str() as ft if "heterogeneous" in ft.lower():
                return "Heterogeneous"
            case str() as ft if "kmeans" in ft.lower():
                return "KMeans"
            case str() as ft if "linear" in ft.lower():
                return "LinReg"
            case str() as ft if "logistic" in ft.lower():
                return "LogReg"
            case str() as ft if "regressor" in ft.lower() and "forest" in ft.lower():
                return "RFR"
            case str() as ft if "classifier" in ft.lower() and "forest" in ft.lower():
                return "RFC"
            case _:
                raise ValueError(f"Unrecognized type in text: {text}")
        return text.title()

    fig.for_each_annotation(lambda a: a.update(text=to_title(a.text)))
    fig.update_yaxes(
        title_text="",
        ticks="outside",
        ticklen=4,
        tickwidth=1,
        tickfont=dict(size=11, family=font_family, color="#222"),
        showticklabels=False,
    )

    # Apply x-axis styling to all facets, but do NOT set a title here
    fig.update_xaxes(
        title_text="",
        showgrid=True,
        gridcolor="rgba(0,0,0,0.08)",
        ticks="outside",
        ticklen=4,
        tickwidth=1,
    )

    fig.update_layout(
        template="simple_white",
        width=520,
        height=facet_height + facet_height * len(workloads_order),
        margin=dict(t=40, b=40, l=80, r=30),
        font=dict(size=base_font_size, family=font_family, color="#111"),
        legend=dict(
            title="Models",
            orientation="h",
            x=0.5,
            xanchor="center",
            y=-0.10,
            yanchor="top",
            bgcolor="rgba(255,255,255,0.0)",
            borderwidth=0,
            font=dict(size=12, family=font_family),
        ),
    )

    # ---- Only show the x-axis title on the bottom-most facet row ----
    bottom_workload = workloads_order[-1] if workloads_order else None
    if bottom_workload is not None:
        # clear any titles everywhere (safety)
        fig.for_each_xaxis(lambda ax: ax.update(title_text=""))

        # set title on bottom row for each facet_col
        for ptype in point_types_order:
            xref, _ = axis_lookup.get((ptype, bottom_workload), (None, None))
            if not xref:
                continue
            layout_key = "xaxis" if xref == "x" else f"xaxis{xref[1:]}"
            fig.layout[layout_key].title = dict(text="Absolute Percentage Error (%)")
    # ----------------------------------------------------------------

    for _, row in stats.iterrows():
        workload = str(row["workload"])
        ptype = str(row["point_type"])
        xref, yref = axis_lookup.get((ptype, workload), (None, None))
        if xref is None:
            continue
        color = color_map.get(row["model"], "#333333")
        top_offset = max(row["max_error"] * 0.04, 1.5)
        bottom_offset = max(row["min_error"] * 0.04, 1.0)
        fig.add_annotation(
            x=row["max_error"] + top_offset,
            y=row["model"],
            text=f"{row['max_error']:.1f}",
            showarrow=False,
            xanchor="left",
            yanchor="bottom",
            font=dict(size=10, color=color),
            bgcolor="rgba(255,255,255,0.55)",
            bordercolor=color,
            borderwidth=1,
            borderpad=4,
            xref=xref,
            yref=yref,
        )
        fig.add_annotation(
            x=max(row["min_error"] - bottom_offset, 0),
            y=row["model"],
            text=f"{row['min_error']:.1f}%",
            showarrow=False,
            xanchor="right",
            yanchor="bottom",
            font=dict(size=10, color=color),
            bgcolor="rgba(255,255,255,0.55)",
            bordercolor=color,
            borderwidth=1,
            borderpad=4,
            xref=xref,
            yref=yref,
        )
        fig.add_annotation(
            x=row["mean_error"],
            y=row["model"],
            text=f"{row['mean_error']:.1f}%",
            showarrow=False,
            xanchor="center",
            yanchor="bottom",
            font=dict(size=10, color=color),
            bgcolor="rgba(255,255,255,0.55)",
            bordercolor=color,
            borderwidth=1,
            borderpad=4,
            xref=xref,
            yref=yref,
        )

    fig.update_traces(marker=dict(opacity=0.85))
    return fig
