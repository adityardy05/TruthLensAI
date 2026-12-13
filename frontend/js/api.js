async function submitVerification(mode, onProgress) {
    let response;

    if (mode === 'image') {
        const file = document.getElementById('img-upload')?.files?.[0];
        if (!file) throw new Error('Select an image before analyzing it.');
        const body = new FormData();
        body.append('image', file);
        response = await fetch('/api/v1/verify/start', { method: 'POST', body });
    } else if (mode === 'url') {
        const url = document.getElementById('url-input')?.value.trim();
        response = await fetch('/api/v1/verify/start', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ mode: 'url', url })
        });
    } else {
        response = await fetch('/api/v1/verify/start', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ mode: 'text', claim: getCurrentClaimText() })
        });
    }

    const started = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(started.error || 'Could not start verification.');
    if (!started.job_id) throw new Error('Backend did not return a verification job ID.');

    // Poll with bounded duration and bounded transient-network retries.
    // A client timeout does not cancel the backend worker.
    const POLL_INTERVAL_MS = 650;
    const MAX_DURATION_MS = 5 * 60 * 1000;
    const MAX_CONSECUTIVE_NETWORK_ERRORS = 5;
    const startedAt = Date.now();
    let lastSequence = 0;
    let consecutiveNetworkErrors = 0;

    while (Date.now() - startedAt < MAX_DURATION_MS) {
        await new Promise(resolve => setTimeout(resolve, POLL_INTERVAL_MS));
        let progressResponse;
        let job;
        try {
            progressResponse = await fetch(
                '/api/v1/verify/progress/' + encodeURIComponent(started.job_id),
                { cache: 'no-store' }
            );
            job = await progressResponse.json().catch(() => ({}));
        } catch (error) {
            consecutiveNetworkErrors += 1;
            if (consecutiveNetworkErrors >= MAX_CONSECUTIVE_NETWORK_ERRORS) {
                throw new Error('Lost connection while checking verification progress. Your backend job may still be running; please retry its status shortly.');
            }
            await new Promise(resolve => setTimeout(resolve, Math.min(1000 * consecutiveNetworkErrors, 4000)));
            continue;
        }

        consecutiveNetworkErrors = 0;
        if (!progressResponse.ok) {
            throw new Error(job.error || 'Could not read verification progress.');
        }

        const events = Array.isArray(job.events) ? job.events : [];
        for (const event of events) {
            const sequence = Number(event.sequence) || 0;
            if (sequence > lastSequence) {
                lastSequence = sequence;
                if (typeof onProgress === 'function') onProgress(event);
            }
        }

        if (job.status === 'completed') return job.result;
        if (job.status === 'failed') {
            throw new Error(job.error || 'Verification failed in the backend.');
        }
    }
    throw new Error('Verification is taking longer than five minutes. The backend job may still be running; please check again shortly.');
}
