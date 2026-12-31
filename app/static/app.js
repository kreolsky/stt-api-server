// Страница: выбор файлов, очередь по одному и список результатов.

import { loadModels, transcribe } from './api.js';

const modelSelect = document.getElementById('model');
const fileInput = document.getElementById('files');
const drop = document.querySelector('.drop');
const list = document.getElementById('list');
const template = document.getElementById('item');

let queue = [];
let current = null;

function addFiles(files) {
    for (const file of files) {
        const item = template.content.cloneNode(true).querySelector('details');
        item.querySelector('.name').textContent = file.name;
        setStatus(item, 'waiting');
        list.append(item);
        queue.push({ file, item, model: modelSelect.value });
    }
    if (!current) {
        processQueue();
    }
}

async function processQueue() {
    while ((current = queue.shift())) {
        const { file, item, model } = current;
        setStatus(item, 'processing…');
        try {
            const result = await transcribe(file, model);
            showText(item, result.text);
            showDownload(item, file.name, result.text);
            setStatus(item, `${result.model}, ${result.processing_time.toFixed(1)} s`);
        } catch (error) {
            showText(item, error.message);
            item.classList.add('failed');
            setStatus(item, 'error');
        }
    }
}

function setStatus(item, text) {
    item.querySelector('.status').textContent = text;
}

function showText(item, text) {
    item.querySelector('textarea').value = text;
    item.open = true;
}

function showDownload(item, fileName, text) {
    const link = item.querySelector('.download');
    link.href = URL.createObjectURL(new Blob([text], { type: 'text/plain' }));
    link.download = `${fileName.replace(/\.[^.]+$/, '')}.txt`;
    item.querySelector('.actions').hidden = false;
}

function copyText(button) {
    button.closest('details').querySelector('textarea').select();
    // WHY: navigator.clipboard есть только на HTTPS и localhost, а сервис работает по HTTP.
    button.textContent = document.execCommand('copy') ? 'Copied' : 'Copy failed';
    setTimeout(() => (button.textContent = 'Copy'), 1500);
}

/** Убирает всё, кроме файла в работе: сервис уже считает его, и ответ нужно куда-то показать. */
function clearList() {
    queue = [];
    for (const item of [...list.children]) {
        if (item !== current?.item) {
            URL.revokeObjectURL(item.querySelector('.download').href);
            item.remove();
        }
    }
}

fileInput.addEventListener('change', () => {
    addFiles(fileInput.files);
    // Иначе повторный выбор того же файла не вызовет change.
    fileInput.value = '';
});

// На всей странице: файл, брошенный мимо рамки, браузер открыл бы вместо неё.
document.addEventListener('dragover', (event) => {
    event.preventDefault();
    drop.classList.add('over');
});
document.addEventListener('dragleave', () => drop.classList.remove('over'));
document.addEventListener('drop', (event) => {
    event.preventDefault();
    drop.classList.remove('over');
    addFiles(event.dataTransfer.files);
});

list.addEventListener('click', (event) => {
    if (event.target.matches('.copy')) {
        copyText(event.target);
    }
});
document.getElementById('clear').addEventListener('click', clearList);

// Без списка моделей страница работает: остаётся вариант default.
loadModels()
    .then((names) => modelSelect.replaceChildren(...names.map((name) => new Option(name))))
    .catch((error) => console.error('Список моделей не загружен:', error));
