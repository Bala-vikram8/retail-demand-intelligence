export type UserRole = "viewer" | "analyst" | "model_reviewer" | "administrator";

export class ApiError extends Error {
  status: number;
  errorCode: string;

  constructor(status: number, errorCode: string, message: string) {
    super(message);
    this.status = status;
    this.errorCode = errorCode;
  }
}

export async function apiFetch<T>(
  path: string,
  role: UserRole,
  options: RequestInit = {}
): Promise<T> {
  const headers: Record<string, string> = {
    "Content-Type": "application/json",
    "X-Demo-Role": role,
    "X-Demo-User": `ops_${role}`,
    ...(options.headers as Record<string, string> | undefined),
  };

  const res = await fetch(path, {
    ...options,
    headers,
    cache: "no-store",
  });

  if (!res.ok) {
    let errorCode = `HTTP_${res.status}`;
    let message = `Request failed (${res.status})`;
    try {
      const errJson = await res.json();
      errorCode = errJson.error_code || errorCode;
      message = errJson.message || message;
    } catch {
      // ignore non-json body
    }
    throw new ApiError(res.status, errorCode, message);
  }

  return (await res.json()) as T;
}
