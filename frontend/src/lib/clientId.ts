const STORAGE_KEY = "marianne_client_id";
let cachedClientId: string | null = null;

function generateUuid(): string {
  if (typeof crypto !== "undefined" && typeof crypto.randomUUID === "function") {
    return crypto.randomUUID();
  }
  return "xxxxxxxx-xxxx-4xxx-yxxx-xxxxxxxxxxxx".replace(/[xy]/g, (char) => {
    const rand = Math.floor(Math.random() * 16);
    const value = char === "x" ? rand : (rand & 0x3) | 0x8;
    return value.toString(16);
  });
}

export function getClientId(): string {
  if (cachedClientId) {
    return cachedClientId;
  }

  try {
    const existing = window.localStorage.getItem(STORAGE_KEY);
    if (existing && /^[a-zA-Z0-9_-]{8,64}$/.test(existing)) {
      cachedClientId = existing;
      return existing;
    }
    const created = generateUuid();
    window.localStorage.setItem(STORAGE_KEY, created);
    cachedClientId = created;
    return created;
  } catch {
    cachedClientId = generateUuid();
    return cachedClientId;
  }
}

export function resetClientIdCache(): void {
  cachedClientId = null;
}
