// Thin fetch wrapper. `fetchImpl` is injectable so the logic can be unit-tested without a browser.

export class ApiError extends Error {
  constructor(status, message) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

// FastAPI returns `detail` as a string (HTTPException) or a list of {loc, msg} (validation errors).
export function formatDetail(detail) {
  if (typeof detail === "string") return detail;
  if (Array.isArray(detail)) {
    return detail
      .map((d) => {
        const where = Array.isArray(d.loc) ? d.loc.filter((p) => p !== "body").join(".") : "";
        return where ? `${where}: ${d.msg}` : d.msg;
      })
      .join("; ");
  }
  return null;
}

export function createApi(fetchImpl = (...args) => fetch(...args), base = "/api") {
  async function request(path, options = {}) {
    let res;
    try {
      res = await fetchImpl(base + path, {
        headers: { "Content-Type": "application/json" },
        ...options,
      });
    } catch {
      throw new ApiError(0, "Cannot reach the DocFlow API. Is the server running?");
    }
    if (!res.ok) {
      let message = res.statusText || `HTTP ${res.status}`;
      try {
        const body = await res.json();
        message = formatDetail(body.detail) ?? message;
      } catch {
        /* body was not JSON; keep the status text */
      }
      throw new ApiError(res.status, message);
    }
    return res.json();
  }

  return {
    queue: (limit = 100) => request(`/queue?limit=${limit}`),
    stats: () => request("/stats"),
    run: (id) => request(`/runs/${encodeURIComponent(id)}`),
    review: (id, payload) =>
      request(`/runs/${encodeURIComponent(id)}/review`, {
        method: "POST",
        body: JSON.stringify(payload),
      }),
    examples: (limit = 1000) => request(`/examples?limit=${limit}`),
  };
}
