import http from "k6/http";
import { check, sleep } from "k6";
import { Rate, Trend } from "k6/metrics";

const BASE_URL = __ENV.BASE_URL || "http://localhost:8080";

const IMAGE = open("./sample_image.jpg", "b");

const errorRate = new Rate("prediction_errors");
const inferenceTime = new Trend("inference_time_ms");

// ── Scenarios ───────────────────────────────────────────────────────────────

export const options = {
  scenarios: {
    // Main scenario: 10+ concurrent users hitting /predict
    single_predict: {
      executor: "ramping-vus",
      startVUs: 0,
      stages: [
        { duration: "10s", target: 5 },
        { duration: "30s", target: 10 },
        { duration: "10s", target: 15 },
        { duration: "10s", target: 0 },
      ],
      exec: "singlePredict",
    },
  },
  thresholds: {
    http_req_duration: ["p(95)<5000"],
    http_req_failed: ["rate<0.05"],
    prediction_errors: ["rate<0.05"],
  },
};

// ── Single image prediction ─────────────────────────────────────────────────

export function singlePredict() {
  const res = http.post(`${BASE_URL}/predict`, {
    image: http.file(IMAGE, "test.jpg", "image/jpeg"),
  });

  const success = check(res, {
    "status is 200": (r) => r.status === 200,
    "has detections field": (r) => {
      try {
        return JSON.parse(r.body).detections !== undefined;
      } catch {
        return false;
      }
    },
    "has total_time_ms": (r) => {
      try {
        return JSON.parse(r.body).total_time_ms !== undefined;
      } catch {
        return false;
      }
    },
  });

  errorRate.add(!success);

  if (res.status === 200) {
    try {
      const body = JSON.parse(res.body);
      inferenceTime.add(body.inference_time_ms || 0);
    } catch {
      // ignore parse errors
    }
  }

  sleep(0.5);
}

// ── Health check (runs once as setup) ───────────────────────────────────────

export function setup() {
  const healthRes = http.get(`${BASE_URL}/health`);
  console.log(`Health check: ${healthRes.status} - ${healthRes.body}`);

  if (healthRes.status !== 200) {
    console.warn("WARNING: API health check failed. Tests may fail.");
  }

  return { healthy: healthRes.status === 200 };
}
