// Запросы к сервису. Адреса относительные: страница работает и напрямую, и за прокси с префиксом.

/** Имена моделей; модель по умолчанию — первая. */
export async function loadModels() {
    const { model, models } = await readJson(await fetch('health'));
    return [model, ...models.filter((name) => name !== model)];
}

/** Распознаёт файл; пустая model — модель сервиса по умолчанию. */
export async function transcribe(file, model) {
    const form = new FormData();
    form.append('file', file);
    if (model) {
        form.append('model', model);
    }
    return readJson(await fetch('v1/audio/transcriptions', { method: 'POST', body: form }));
}

async function readJson(response) {
    // WHY: прокси отвечает на свои ошибки (413, 502) HTML-страницей, а не JSON.
    const body = await response.json().catch(() => null);
    if (!response.ok || body === null) {
        throw new Error(body?.error?.message ?? `HTTP ${response.status}`);
    }
    return body;
}
