import os

from flask import Flask, Response, jsonify, render_template, request
from werkzeug.exceptions import RequestEntityTooLarge

from src.logger import logging
from src.services.fleet_service import fleet_service
from src.utils.maintenance import (
    DEFAULT_CRITICAL_THRESHOLD,
    DEFAULT_WARNING_THRESHOLD,
)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = (
    4 if os.environ.get("VERCEL") else 16
) * 1024 * 1024


def _parse_thresholds_from_request():
    critical = request.args.get("critical", DEFAULT_CRITICAL_THRESHOLD)
    warning = request.args.get("warning", DEFAULT_WARNING_THRESHOLD)
    return critical, warning


# =====================================================================
# Page Routes (6-Page Industrial Analytics Dashboard)
# =====================================================================


@app.route("/")
def page_overview():
    return render_template("index.html", initial_page="overview", initial_unit=None)


@app.route("/engine")
@app.route("/engine/<int:unit_id>")
def page_engine_analysis(unit_id=None):
    return render_template("index.html", initial_page="engine", initial_unit=unit_id)


@app.route("/maintenance")
def page_maintenance_center():
    return render_template("index.html", initial_page="maintenance", initial_unit=None)


@app.route("/upload")
def page_upload_predict():
    return render_template("index.html", initial_page="upload", initial_unit=None)


@app.route("/performance")
def page_model_performance():
    return render_template("index.html", initial_page="performance", initial_unit=None)


@app.route("/project")
def page_project_info():
    return render_template("index.html", initial_page="project", initial_unit=None)


# =====================================================================
# REST API Endpoints
# =====================================================================


@app.route("/api/health", methods=["GET"])
def api_health():
    try:
        return jsonify(fleet_service.get_health_status()), 200
    except Exception as exc:
        logging.exception("Health check failed")
        return jsonify({"status": "error", "error": str(exc)}), 500


@app.route("/api/fleet", methods=["GET"])
def api_fleet():
    try:
        critical, warning = _parse_thresholds_from_request()
        search = request.args.get("search", "")
        status_filter = request.args.get("status", "all")
        sort_by = request.args.get("sort", "predicted_rul")
        sort_order = request.args.get("order", "asc")

        data = fleet_service.get_fleet_overview(
            critical_threshold=critical,
            warning_threshold=warning,
            search=search,
            status_filter=status_filter,
            sort_by=sort_by,
            sort_order=sort_order,
        )
        return jsonify(data), 200
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        logging.exception("Error generating fleet overview")
        return jsonify({"error": f"Failed to load fleet overview: {exc}"}), 500


@app.route("/api/engines", methods=["GET"])
def api_engines():
    try:
        critical, warning = _parse_thresholds_from_request()
        items = fleet_service.get_engine_list(
            critical_threshold=critical,
            warning_threshold=warning,
        )
        return jsonify({"engines": items, "count": len(items)}), 200
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        logging.exception("Error listing engines")
        return jsonify({"error": f"Failed to list engines: {exc}"}), 500


@app.route("/api/engine/<int:unit_id>", methods=["GET"])
def api_engine_detail(unit_id: int):
    try:
        critical, warning = _parse_thresholds_from_request()
        cycle_raw = request.args.get("cycle", None)
        cycle_val = int(cycle_raw) if cycle_raw not in (None, "") else None

        data = fleet_service.get_engine_details(
            unit_id=unit_id,
            cycle=cycle_val,
            critical_threshold=critical,
            warning_threshold=warning,
        )
        return jsonify(data), 200
    except LookupError as exc:
        return jsonify({"error": str(exc)}), 404
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        logging.exception(f"Error loading engine details for unit {unit_id}")
        return jsonify({"error": f"Failed to analyze engine {unit_id}: {exc}"}), 500


@app.route("/api/maintenance", methods=["GET"])
def api_maintenance():
    try:
        critical, warning = _parse_thresholds_from_request()
        data = fleet_service.get_maintenance_center(
            critical_threshold=critical,
            warning_threshold=warning,
        )
        return jsonify(data), 200
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        logging.exception("Error loading maintenance center")
        return jsonify({"error": f"Failed to load maintenance queue: {exc}"}), 500


@app.route("/api/upload", methods=["POST"])
def api_upload():
    try:
        if "file" not in request.files:
            return jsonify({"error": "No file part provided in the upload request."}), 400

        uploaded_file = request.files["file"]
        if not uploaded_file or not uploaded_file.filename:
            return jsonify({"error": "Please select a .csv or .txt sensor data file to upload."}), 400

        critical, warning = _parse_thresholds_from_request()
        file_bytes = uploaded_file.read()

        result = fleet_service.process_uploaded_file(
            file_bytes=file_bytes,
            filename=uploaded_file.filename,
            critical_threshold=critical,
            warning_threshold=warning,
        )
        return jsonify(result), 200
    except ValueError as exc:
        return jsonify({"error": str(exc), "validation": {"valid": False}}), 400
    except RequestEntityTooLarge:
        raise
    except Exception as exc:
        logging.exception("Error processing uploaded sensor dataset")
        return jsonify({"error": f"Upload prediction failed: {exc}"}), 500


@app.route("/api/upload/sample", methods=["GET"])
def api_upload_sample():
    try:
        csv_content = fleet_service.generate_sample_upload_csv()
        return Response(
            csv_content,
            mimetype="text/csv",
            headers={
                "Content-Disposition": "attachment; filename=nasa_fd001_sample_6_engines.csv"
            },
        )
    except Exception as exc:
        logging.exception("Error generating sample CSV")
        return jsonify({"error": f"Failed to generate sample file: {exc}"}), 500


@app.route("/api/performance", methods=["GET"])
def api_performance():
    try:
        return jsonify(fleet_service.get_model_performance()), 200
    except FileNotFoundError as exc:
        return jsonify({"error": str(exc)}), 404
    except Exception as exc:
        logging.exception("Error loading model performance metrics")
        return jsonify({"error": f"Failed to load model performance metrics: {exc}"}), 500


@app.errorhandler(413)
def handle_file_too_large(_err):
    max_upload_mb = app.config["MAX_CONTENT_LENGTH"] // (1024 * 1024)
    return jsonify({"error": f"Uploaded file exceeds the {max_upload_mb} MB size limit."}), 413


@app.errorhandler(404)
def handle_not_found(_err):
    if request.path.startswith("/api/"):
        return jsonify({"error": "API endpoint not found."}), 404
    return render_template("index.html", initial_page="overview", initial_unit=None), 404


if __name__ == "__main__":
    debug_enabled = os.environ.get("FLASK_DEBUG", "0") == "1"
    host = os.environ.get("FLASK_HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "5000"))
    logging.info(f"Starting Predictive Maintenance Dashboard on http://{host}:{port} (debug={debug_enabled})")
    app.run(host=host, port=port, debug=debug_enabled)
