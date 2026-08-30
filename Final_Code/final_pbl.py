from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from pandas.plotting import scatter_matrix
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor


DATA_DIR = Path("/Users/poorvi/Desktop/pbl")
OUTPUT_DIR = DATA_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

COUNTRY_COLUMN = "Country"
YEAR_COLUMN = "Year"
LITERACY_COLUMN = "Literacy"
TARGET_COLUMN = "Life expectancy"
MORTALITY_COLUMN = "Adult mortality rate"
DOCTORS_COLUMN = "Medical doctors"
UNEMPLOYMENT_COLUMN = "Unemployment"
URBAN_POPULATION_COLUMN = "Urban Population"
GDP_COLUMN = "Gross capital fromation"
HEALTH_EXPENDITURE_COLUMN = "Current health expenditure"
WATER_ACCESS_COLUMN = "Water access"
SANITATION_COLUMN = "Sanitation"

MODEL_NAMES = {
    "Linear Regression": LinearRegression(),
    "Decision Tree": DecisionTreeRegressor(random_state=42),
    "Random Forest": RandomForestRegressor(random_state=42),
    "Gradient Boosting": GradientBoostingRegressor(random_state=42),
    "SVR": SVR(),
    "Neural Network": MLPRegressor(max_iter=1000, random_state=42),
}

VISUALIZATION_FILES = [
    "actual_vs_predicted.png",
    "adult_mortality_rate_vs_life_expectancy.png",
    "average_life_expectancy_by_year.png",
    "correlation_heatmap.png",
    "country_trend_graph.png",
    "feature_importance.png",
    "gross_capital_fromation_vs_life_expectancy.png",
    "india_trend.png",
    "life_expectancy_distribution.png",
    "life_expectancy_vs_doctors.png",
    "life_vs_gdp_urban.png",
    "medical_doctors_vs_life_expectancy.png",
    "missing_values_after_cleaning.png",
    "model_comparison.png",
    "model_comparison_requested.png",
    "pairplot.png",
    "top_10_life_expectancy.png",
    "water_access_vs_life_expectancy.png",
]


def load_who_indicator(filename, column_name, dim1_filter=None, dim2_filter=None):
    dataframe = pd.read_csv(DATA_DIR / filename)

    if dim1_filter is not None and "Dim1" in dataframe.columns:
        dataframe = dataframe[dataframe["Dim1"] == dim1_filter]

    if dim2_filter is not None and "Dim2" in dataframe.columns:
        dataframe = dataframe[dataframe["Dim2"] == dim2_filter]

    dataframe = dataframe[["Location", "Period", "FactValueNumeric"]].copy()
    dataframe.columns = [COUNTRY_COLUMN, YEAR_COLUMN, column_name]
    dataframe[YEAR_COLUMN] = pd.to_numeric(dataframe[YEAR_COLUMN], errors="coerce")
    dataframe[column_name] = pd.to_numeric(dataframe[column_name], errors="coerce")
    dataframe = dataframe.dropna(subset=[COUNTRY_COLUMN, YEAR_COLUMN])
    return dataframe.drop_duplicates(subset=[COUNTRY_COLUMN, YEAR_COLUMN])


def load_world_bank_indicator(filename, column_name):
    dataframe = pd.read_csv(DATA_DIR / filename, skiprows=4)
    year_columns = [column for column in dataframe.columns if str(column).isdigit()]
    dataframe = dataframe[["Country Name", *year_columns]].copy()
    dataframe = dataframe.melt(
        id_vars="Country Name",
        var_name=YEAR_COLUMN,
        value_name=column_name,
    )
    dataframe = dataframe.rename(columns={"Country Name": COUNTRY_COLUMN})
    dataframe[YEAR_COLUMN] = pd.to_numeric(dataframe[YEAR_COLUMN], errors="coerce")
    dataframe[column_name] = pd.to_numeric(dataframe[column_name], errors="coerce")
    dataframe = dataframe.dropna(subset=[COUNTRY_COLUMN, YEAR_COLUMN])
    return dataframe.drop_duplicates(subset=[COUNTRY_COLUMN, YEAR_COLUMN])


def save_plot(figure, filename):
    figure.tight_layout()
    figure.savefig(OUTPUT_DIR / filename, dpi=220, bbox_inches="tight")
    plt.close(figure)


def merge_datasets(base_dataframe, additional_dataframes):
    merged_dataframe = base_dataframe.copy()
    for dataframe in additional_dataframes:
        merged_dataframe = merged_dataframe.merge(
            dataframe,
            on=[COUNTRY_COLUMN, YEAR_COLUMN],
            how="left",
        )
    return merged_dataframe.sort_values([COUNTRY_COLUMN, YEAR_COLUMN]).reset_index(drop=True)


def fill_missing_values(country_year_dataframe):
    filled_dataframe = country_year_dataframe.copy()
    numeric_columns = filled_dataframe.select_dtypes(include="number").columns.tolist()
    feature_columns = [column for column in numeric_columns if column != TARGET_COLUMN]

    for feature_name in feature_columns:
        filled_dataframe[feature_name] = (
            filled_dataframe.groupby(COUNTRY_COLUMN)[feature_name]
            .transform(lambda values: values.interpolate(limit_direction="both").ffill().bfill())
        )
        filled_dataframe[feature_name] = filled_dataframe[feature_name].fillna(
            filled_dataframe[feature_name].median()
        )

    return filled_dataframe


def prepare_train_test_data(cleaned_dataframe):
    prediction_details = cleaned_dataframe.drop(columns=[TARGET_COLUMN]).copy()
    feature_matrix = cleaned_dataframe.drop(columns=[TARGET_COLUMN, COUNTRY_COLUMN])
    target_values = cleaned_dataframe[TARGET_COLUMN]

    (
        X_train,
        X_test,
        y_train,
        y_test,
        prediction_details_train,
        prediction_details_test,
    ) = train_test_split(
        feature_matrix,
        target_values,
        prediction_details,
        test_size=0.2,
        random_state=42,
    )

    imputer = SimpleImputer(strategy="median")
    X_train_imputed = pd.DataFrame(
        imputer.fit_transform(X_train),
        columns=feature_matrix.columns,
        index=X_train.index,
    )
    X_test_imputed = pd.DataFrame(
        imputer.transform(X_test),
        columns=feature_matrix.columns,
        index=X_test.index,
    )

    return (
        feature_matrix.columns.tolist(),
        X_train_imputed,
        X_test_imputed,
        y_train,
        y_test,
        prediction_details_train,
        prediction_details_test,
    )


def build_prediction_dataframe(model_name, prediction_details, actual_values, predicted_values):
    return pd.DataFrame(
        {
            "Model Name": model_name,
            "Predicted Target": "Life Expectancy",
            COUNTRY_COLUMN: prediction_details[COUNTRY_COLUMN].values,
            YEAR_COLUMN: prediction_details[YEAR_COLUMN].values,
            MORTALITY_COLUMN: prediction_details[MORTALITY_COLUMN].values,
            DOCTORS_COLUMN: prediction_details[DOCTORS_COLUMN].values,
            WATER_ACCESS_COLUMN: prediction_details[WATER_ACCESS_COLUMN].values,
            LITERACY_COLUMN: prediction_details[LITERACY_COLUMN].values,
            UNEMPLOYMENT_COLUMN: prediction_details[UNEMPLOYMENT_COLUMN].values,
            URBAN_POPULATION_COLUMN: prediction_details[URBAN_POPULATION_COLUMN].values,
            GDP_COLUMN: prediction_details[GDP_COLUMN].values,
            HEALTH_EXPENDITURE_COLUMN: prediction_details[HEALTH_EXPENDITURE_COLUMN].values,
            SANITATION_COLUMN: prediction_details[SANITATION_COLUMN].values,
            "Actual Life expectancy": actual_values.values,
            "Predicted Life expectancy": predicted_values,
        }
    )


def train_and_evaluate_models(X_train, X_test, y_train, y_test, prediction_details):
    model_results = []
    prediction_tables = []
    trained_models = {}

    for model_name, model in MODEL_NAMES.items():
        print(f"\n{model_name}")
        model.fit(X_train, y_train)
        predicted_values = model.predict(X_test)

        mse_value = mean_squared_error(y_test, predicted_values)
        r2_value = r2_score(y_test, predicted_values)

        print("R2:", r2_value)
        print("MSE:", mse_value)

        prediction_table = build_prediction_dataframe(
            model_name,
            prediction_details,
            y_test,
            predicted_values,
        )
        prediction_tables.append(prediction_table)
        trained_models[model_name] = model

        prediction_filename = f"{model_name.replace(' ', '_').lower()}_predictions.csv"
        prediction_table.to_csv(OUTPUT_DIR / prediction_filename, index=False)

        model_results.append(
            {
                "Model": model_name,
                "R2": r2_value,
                "MSE": mse_value,
                "Prediction_File": prediction_filename,
            }
        )

    results_dataframe = pd.DataFrame(model_results).sort_values(
        by=["R2", "MSE"],
        ascending=[False, True],
    )
    all_predictions = pd.concat(prediction_tables, ignore_index=True)
    return results_dataframe, all_predictions, trained_models


def export_summary_files(cleaned_dataframe, model_results, all_predictions):
    model_results.to_csv(OUTPUT_DIR / "model_results.csv", index=False)
    all_predictions.to_csv(OUTPUT_DIR / "all_predictions.csv", index=False)

    best_model = model_results.iloc[0]
    with open(OUTPUT_DIR / "best_model.txt", "w", encoding="utf-8") as summary_file:
        summary_file.write(f"Best Model: {best_model['Model']}\n")
        summary_file.write(f"R2: {best_model['R2']}\n")
        summary_file.write(f"MSE: {best_model['MSE']}\n")
        summary_file.write(f"Prediction File: {best_model['Prediction_File']}\n")

    visualization_index = pd.DataFrame({"Visualization File": VISUALIZATION_FILES})
    with pd.ExcelWriter(OUTPUT_DIR / "all_results.xlsx") as writer:
        cleaned_dataframe.to_excel(writer, sheet_name="cleaned_dataset", index=False)
        model_results.to_excel(writer, sheet_name="model_results", index=False)
        all_predictions.to_excel(writer, sheet_name="all_predictions", index=False)
        visualization_index.to_excel(writer, sheet_name="visualizations", index=False)


def create_visualizations(cleaned_dataframe, model_results, all_predictions, trained_models, feature_names):
    plt.style.use("ggplot")

    india_data = cleaned_dataframe[cleaned_dataframe[COUNTRY_COLUMN] == "India"].sort_values(YEAR_COLUMN)

    figure, axis = plt.subplots(figsize=(11, 5.5))
    axis.set_facecolor("#fff7ef")
    figure.patch.set_facecolor("#fff7ef")
    axis.plot(india_data[YEAR_COLUMN], india_data[TARGET_COLUMN], color="#ff5a5f", linewidth=3, marker="o", markersize=6)
    axis.fill_between(india_data[YEAR_COLUMN], india_data[TARGET_COLUMN], color="#ffb347", alpha=0.25)
    axis.set_title("India Life Expectancy Trend", fontsize=15, fontweight="bold", color="#8c2f39")
    axis.set_xlabel("Year")
    axis.set_ylabel(TARGET_COLUMN)
    axis.grid(alpha=0.25, color="#d95d39")
    save_plot(figure, "india_trend.png")

    figure, axis = plt.subplots(figsize=(10, 6))
    axis.set_facecolor("#f4f9ff")
    figure.patch.set_facecolor("#f4f9ff")
    scatter = axis.scatter(
        cleaned_dataframe[GDP_COLUMN],
        cleaned_dataframe[TARGET_COLUMN],
        c=cleaned_dataframe[URBAN_POPULATION_COLUMN],
        cmap="turbo",
        alpha=0.65,
        edgecolors="none",
    )
    axis.set_title("Life Expectancy vs GDP Colored by Urban Population", fontsize=14, fontweight="bold")
    axis.set_xlabel(GDP_COLUMN)
    axis.set_ylabel(TARGET_COLUMN)
    colorbar = figure.colorbar(scatter, ax=axis)
    colorbar.set_label(URBAN_POPULATION_COLUMN)
    save_plot(figure, "life_vs_gdp_urban.png")

    figure, axis = plt.subplots(figsize=(10.5, 5.5))
    axis.set_facecolor("#fffdf5")
    figure.patch.set_facecolor("#fffdf5")
    axis.bar(
        model_results["Model"],
        model_results["R2"],
        color=["#ff595e", "#ffca3a", "#8ac926", "#1982c4", "#6a4c93", "#f15bb5"][: len(model_results)],
        edgecolor="#333333",
    )
    axis.set_title("Model Comparison by R2 Score", fontsize=14, fontweight="bold")
    axis.set_ylabel("R2 Score")
    axis.tick_params(axis="x", rotation=25)
    save_plot(figure, "model_comparison.png")

    top_countries = cleaned_dataframe.groupby(COUNTRY_COLUMN, as_index=False)[TARGET_COLUMN].mean()
    top_countries = top_countries.sort_values(TARGET_COLUMN, ascending=False).head(10)
    figure, axis = plt.subplots(figsize=(10.5, 6))
    axis.set_facecolor("#f7f7ff")
    figure.patch.set_facecolor("#f7f7ff")
    axis.barh(
        top_countries[COUNTRY_COLUMN],
        top_countries[TARGET_COLUMN],
        color=["#f94144", "#f3722c", "#f8961e", "#f9844a", "#f9c74f", "#90be6d", "#43aa8b", "#577590", "#277da1", "#4d908e"],
        edgecolor="#2b2d42",
    )
    axis.set_title("Top 10 Countries by Average Life Expectancy", fontsize=14, fontweight="bold")
    axis.set_xlabel("Average Life Expectancy")
    axis.invert_yaxis()
    save_plot(figure, "top_10_life_expectancy.png")

    figure, axis = plt.subplots(figsize=(9, 6))
    figure.patch.set_facecolor("#fffaf3")
    axis.set_facecolor("#fffaf3")
    axis.hist(cleaned_dataframe[TARGET_COLUMN], bins=20, color="#ff6b6b", edgecolor="#7f1d1d", alpha=0.85)
    axis.set_title("Distribution of Life Expectancy", fontweight="bold")
    axis.set_xlabel(TARGET_COLUMN)
    axis.set_ylabel("Count")
    save_plot(figure, "life_expectancy_distribution.png")

    average_by_year = cleaned_dataframe.groupby(YEAR_COLUMN, as_index=False)[TARGET_COLUMN].mean()
    figure, axis = plt.subplots(figsize=(10, 6))
    figure.patch.set_facecolor("#f3fbff")
    axis.set_facecolor("#f3fbff")
    axis.plot(average_by_year[YEAR_COLUMN], average_by_year[TARGET_COLUMN], color="#118ab2", linewidth=3)
    axis.fill_between(average_by_year[YEAR_COLUMN], average_by_year[TARGET_COLUMN], color="#73c2fb", alpha=0.3)
    axis.set_title("Average Life Expectancy by Year", fontweight="bold")
    axis.set_xlabel("Year")
    axis.set_ylabel(TARGET_COLUMN)
    save_plot(figure, "average_life_expectancy_by_year.png")

    figure, axis = plt.subplots(figsize=(9, 6))
    figure.patch.set_facecolor("#f8fff4")
    axis.set_facecolor("#f8fff4")
    axis.scatter(cleaned_dataframe[DOCTORS_COLUMN], cleaned_dataframe[TARGET_COLUMN], color="#06d6a0", alpha=0.55, edgecolors="none")
    axis.set_title("Life Expectancy vs Doctors", fontweight="bold")
    axis.set_xlabel(DOCTORS_COLUMN)
    axis.set_ylabel(TARGET_COLUMN)
    save_plot(figure, "life_expectancy_vs_doctors.png")

    missing_values = cleaned_dataframe.isna().sum()
    missing_values = missing_values[missing_values.index != COUNTRY_COLUMN]
    figure, axis = plt.subplots(figsize=(12, 6))
    figure.patch.set_facecolor("#fff5fb")
    axis.set_facecolor("#fff5fb")
    axis.bar(missing_values.index, missing_values.values, color="#b5179e", edgecolor="#560bad")
    axis.set_title("Missing Values After Cleaning", fontweight="bold")
    axis.tick_params(axis="x", rotation=30)
    axis.set_ylabel("Count")
    save_plot(figure, "missing_values_after_cleaning.png")

    figure, axis = plt.subplots(figsize=(11.5, 5.5))
    axis.set_facecolor("#f7fff7")
    figure.patch.set_facecolor("#f7fff7")
    for country_name, line_color in [
        ("India", "#ef476f"),
        ("China", "#118ab2"),
        ("United States of America", "#06d6a0"),
        ("Japan", "#ffd166"),
    ]:
        country_history = cleaned_dataframe[cleaned_dataframe[COUNTRY_COLUMN] == country_name].sort_values(YEAR_COLUMN)
        if not country_history.empty:
            axis.plot(
                country_history[YEAR_COLUMN],
                country_history[TARGET_COLUMN],
                marker="o",
                linewidth=2.5,
                label=country_name,
                color=line_color,
            )
    axis.set_title("Country Trend Graph: Life Expectancy Over Time", fontsize=14, fontweight="bold")
    axis.set_xlabel("Year")
    axis.set_ylabel(TARGET_COLUMN)
    axis.legend()
    axis.grid(alpha=0.25)
    save_plot(figure, "country_trend_graph.png")

    figure, axis = plt.subplots(figsize=(10.5, 5.5))
    axis.set_facecolor("#fff8f0")
    figure.patch.set_facecolor("#fff8f0")
    axis.bar(
        model_results["Model"],
        model_results["R2"],
        color=["#ef476f", "#ffd166", "#06d6a0", "#118ab2", "#8338ec", "#ff7f50"][: len(model_results)],
        edgecolor="#2f2f2f",
    )
    axis.set_title("Model Comparison", fontsize=14, fontweight="bold")
    axis.set_ylabel("R2 Score")
    axis.tick_params(axis="x", rotation=25)
    save_plot(figure, "model_comparison_requested.png")

    best_model_name = model_results.iloc[0]["Model"]
    best_predictions = all_predictions[all_predictions["Model Name"] == best_model_name]
    figure, axis = plt.subplots(figsize=(8, 8))
    axis.set_facecolor("#f6f7ff")
    figure.patch.set_facecolor("#f6f7ff")
    axis.scatter(
        best_predictions["Actual Life expectancy"],
        best_predictions["Predicted Life expectancy"],
        color="#118ab2",
        alpha=0.65,
        edgecolors="none",
    )
    min_value = min(best_predictions["Actual Life expectancy"].min(), best_predictions["Predicted Life expectancy"].min())
    max_value = max(best_predictions["Actual Life expectancy"].max(), best_predictions["Predicted Life expectancy"].max())
    axis.plot([min_value, max_value], [min_value, max_value], color="#ef476f", linestyle="--", linewidth=2)
    axis.set_title(f"Actual vs Predicted: {best_model_name}", fontsize=14, fontweight="bold")
    axis.set_xlabel("Actual Life Expectancy")
    axis.set_ylabel("Predicted Life Expectancy")
    save_plot(figure, "actual_vs_predicted.png")

    best_model = trained_models[best_model_name]
    if hasattr(best_model, "feature_importances_"):
        feature_importance = pd.Series(best_model.feature_importances_, index=feature_names).sort_values(ascending=False)
        figure, axis = plt.subplots(figsize=(10.5, 6))
        axis.set_facecolor("#fff6fb")
        figure.patch.set_facecolor("#fff6fb")
        axis.barh(
            feature_importance.index,
            feature_importance.values,
            color=["#f94144", "#f3722c", "#f8961e", "#90be6d", "#43aa8b", "#577590", "#277da1", "#8338ec", "#6a4c93"],
        )
        axis.set_title(f"Feature Importance: {best_model_name}", fontsize=14, fontweight="bold")
        axis.set_xlabel("Importance")
        axis.invert_yaxis()
        save_plot(figure, "feature_importance.png")

    correlation_columns = [
        TARGET_COLUMN,
        MORTALITY_COLUMN,
        DOCTORS_COLUMN,
        WATER_ACCESS_COLUMN,
        LITERACY_COLUMN,
        UNEMPLOYMENT_COLUMN,
        URBAN_POPULATION_COLUMN,
        GDP_COLUMN,
        HEALTH_EXPENDITURE_COLUMN,
        SANITATION_COLUMN,
    ]
    correlation_matrix = cleaned_dataframe[correlation_columns].corr()
    figure, axis = plt.subplots(figsize=(10, 8))
    figure.patch.set_facecolor("#fffaf5")
    axis.set_facecolor("#fffaf5")
    color_map = axis.imshow(correlation_matrix, cmap="coolwarm", vmin=-1, vmax=1)
    axis.set_xticks(range(len(correlation_columns)))
    axis.set_yticks(range(len(correlation_columns)))
    axis.set_xticklabels(correlation_columns, rotation=45, ha="right")
    axis.set_yticklabels(correlation_columns)
    axis.set_title("Correlation Heatmap", fontsize=14, fontweight="bold")
    for row_index in range(len(correlation_columns)):
        for column_index in range(len(correlation_columns)):
            axis.text(
                column_index,
                row_index,
                f"{correlation_matrix.iloc[row_index, column_index]:.2f}",
                ha="center",
                va="center",
                color="black",
                fontsize=8,
            )
    figure.colorbar(color_map, ax=axis, fraction=0.046, pad=0.04)
    save_plot(figure, "correlation_heatmap.png")

    pairplot_columns = [
        TARGET_COLUMN,
        MORTALITY_COLUMN,
        DOCTORS_COLUMN,
        GDP_COLUMN,
        WATER_ACCESS_COLUMN,
    ]
    pairplot_axes = scatter_matrix(
        cleaned_dataframe[pairplot_columns],
        figsize=(12, 12),
        diagonal="hist",
        color="#118ab2",
        alpha=0.55,
        marker="o",
        hist_kwds={"color": "#ef476f", "edgecolor": "#2f2f2f"},
    )
    pairplot_figure = pairplot_axes[0, 0].figure
    pairplot_figure.patch.set_facecolor("#f8fbff")
    pairplot_figure.suptitle("Pairplot", fontsize=16, fontweight="bold", y=0.98)
    pairplot_figure.tight_layout()
    pairplot_figure.savefig(OUTPUT_DIR / "pairplot.png", dpi=220, bbox_inches="tight")
    plt.close(pairplot_figure)

    scatter_plot_details = [
        (MORTALITY_COLUMN, "#ef476f", "adult_mortality_rate_vs_life_expectancy.png"),
        (DOCTORS_COLUMN, "#06d6a0", "medical_doctors_vs_life_expectancy.png"),
        (GDP_COLUMN, "#118ab2", "gross_capital_fromation_vs_life_expectancy.png"),
        (WATER_ACCESS_COLUMN, "#ffd166", "water_access_vs_life_expectancy.png"),
    ]
    for feature_name, plot_color, filename in scatter_plot_details:
        figure, axis = plt.subplots(figsize=(9, 6))
        figure.patch.set_facecolor("#fffdf6")
        axis.set_facecolor("#fffdf6")
        axis.scatter(cleaned_dataframe[feature_name], cleaned_dataframe[TARGET_COLUMN], color=plot_color, alpha=0.55, edgecolors="none")
        axis.set_title(f"{feature_name} vs {TARGET_COLUMN}", fontweight="bold")
        axis.set_xlabel(feature_name)
        axis.set_ylabel(TARGET_COLUMN)
        save_plot(figure, filename)


who_datasets = [
    load_who_indicator("life_expectancy.csv", TARGET_COLUMN, dim1_filter="Both sexes"),
    load_who_indicator("adult_mortality.csv", MORTALITY_COLUMN, dim1_filter="Both sexes"),
    load_who_indicator("medical_Doctors.csv", DOCTORS_COLUMN),
    load_who_indicator("water.csv", WATER_ACCESS_COLUMN, dim1_filter="Total"),
]

world_bank_datasets = [
    load_world_bank_indicator("literacy.csv", LITERACY_COLUMN),
    load_world_bank_indicator("unemployment.csv", UNEMPLOYMENT_COLUMN),
    load_world_bank_indicator("urban_population.csv", URBAN_POPULATION_COLUMN),
    load_world_bank_indicator("gdp.csv", GDP_COLUMN),
    load_world_bank_indicator("health_care_expendture.csv", HEALTH_EXPENDITURE_COLUMN),
    load_world_bank_indicator("sanitation.csv", SANITATION_COLUMN),
]

merged_data = merge_datasets(who_datasets[0], [*who_datasets[1:], *world_bank_datasets])
merged_data.to_csv(OUTPUT_DIR / "merged_dataset.csv", index=False)

cleaned_data = fill_missing_values(merged_data)
cleaned_data.to_csv(OUTPUT_DIR / "cleaned_dataset.csv", index=False)

(
    feature_names,
    X_train_imputed,
    X_test_imputed,
    y_train,
    y_test,
    _prediction_details_train,
    prediction_details_test,
) = prepare_train_test_data(cleaned_data)

X_train_imputed.to_csv(OUTPUT_DIR / "X_train.csv", index=False)
X_test_imputed.to_csv(OUTPUT_DIR / "X_test.csv", index=False)
y_train.to_csv(OUTPUT_DIR / "y_train.csv", index=False)
y_test.to_csv(OUTPUT_DIR / "y_test.csv", index=False)

model_results, all_predictions, trained_models = train_and_evaluate_models(
    X_train_imputed,
    X_test_imputed,
    y_train,
    y_test,
    prediction_details_test,
)

print("\nBest Model:", model_results.iloc[0]["Model"])

export_summary_files(cleaned_data, model_results, all_predictions)
create_visualizations(cleaned_data, model_results, all_predictions, trained_models, feature_names)

print("\nSaved files in:", OUTPUT_DIR)
