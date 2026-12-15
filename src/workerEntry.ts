import { createPdfEngineWorkerController } from './rangeWorker';

export { createPdfEngineWorkerController, type IPdfEngineWorkerControllerOptions, type TPdfEngineWorkerPostReply } from './rangeWorker';

// Only this dedicated worker entry point owns the parent message channel.
function bindDedicatedWorkerScope(): void {
    const workerGlobalScopeCtor: unknown = Reflect.get(globalThis, 'WorkerGlobalScope');
    if (
        typeof self === 'undefined' ||
        typeof workerGlobalScopeCtor !== 'function' ||
        !(self instanceof (workerGlobalScopeCtor as new () => object))
    ) {
        return;
    }
    const postMessageFn: unknown = Reflect.get(self, 'postMessage');
    const addEventListenerFn: unknown = Reflect.get(self, 'addEventListener');
    if (typeof postMessageFn !== 'function' || typeof addEventListenerFn !== 'function') {
        return;
    }
    const postToParent = postMessageFn.bind(self) as (message: unknown, transfer?: Transferable[]) => void;
    const addListener = addEventListenerFn.bind(self) as (type: 'message', listener: (event: MessageEvent<unknown>) => void) => void;
    const controller = createPdfEngineWorkerController((message, transfer) => {
        if (transfer && transfer.length > 0) {
            postToParent(message, transfer);
        } else {
            postToParent(message);
        }
    });
    addListener('message', (event) => {
        void controller.handleMessage(event.data);
    });
}

bindDedicatedWorkerScope();
