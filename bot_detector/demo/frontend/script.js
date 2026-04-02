const API_URL = "http://127.0.0.1:8000/v1/score";
const API_KEY = "demo-key-123";

// Initialize SDK
const sdk = new MouseSDK(API_URL, API_KEY);

// UI Elements
const canvas = document.getElementById('mouse-canvas');
const ctx = canvas.getContext('2d');
const target = document.getElementById('interaction-target');
const coordDisplay = document.getElementById('coord-display');
const eventCount = document.getElementById('event-count');
const loadingOverlay = document.getElementById('loading-overlay');

// Result Elements
const scoreVal = document.getElementById('score-val');
const scoreArc = document.getElementById('score-arc');
const agentType = document.getElementById('agent-type');
const confidence = document.getElementById('confidence');
const latencyDisplay = document.getElementById('latency');
const riskLevel = document.getElementById('risk-level');
const decisionBadge = document.getElementById('decision-badge');
const rationaleText = document.getElementById('rationale-text');

// Resize canvas
function resize() {
    canvas.width = canvas.parentElement.clientWidth;
    canvas.height = canvas.parentElement.clientHeight;
}
window.addEventListener('resize', resize);
resize();

// Recording state
let path = [];
sdk.start();

// Handle Mouse Move
canvas.addEventListener('mousemove', (e) => {
    const rect = canvas.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const y = e.clientY - rect.top;
    
    path.push({x, y});
    coordDisplay.textContent = `X: ${Math.round(x)}, Y: ${Math.round(y)}`;
    
    draw();
});

// Regular UI updates
setInterval(() => {
    eventCount.textContent = `Events: ${sdk.events.length}`;
}, 100);

function draw() {
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    
    if (path.length < 2) return;
    
    ctx.beginPath();
    ctx.strokeStyle = '#6366f1';
    ctx.lineWidth = 2;
    ctx.lineJoin = 'round';
    ctx.moveTo(path[0].x, path[0].y);
    
    for (let i = 1; i < path.length; i++) {
        ctx.lineTo(path[i].x, path[i].y);
    }
    ctx.stroke();
}

// Handle Target Click
target.addEventListener('click', async () => {
    sdk.stop();
    await submitSession();
    
    // Reset for next interaction
    path = [];
    sdk.start();
});

async function submitSession() {
    loadingOverlay.classList.remove('hidden');
    
    // Calculate target coords relative to canvas
    const rect = canvas.getBoundingClientRect();
    const targetRect = target.getBoundingClientRect();
    const tx = (targetRect.left + targetRect.width/2) - rect.left;
    const ty = (targetRect.top + targetRect.height/2) - rect.top;

    const result = await sdk.submit(tx, ty);
    loadingOverlay.classList.add('hidden');
    
    if (result) {
        updateUI(result);
    }
}

function updateUI(data) {
    // Update Score
    scoreVal.textContent = data.score.toFixed(2);
    const dashOffset = 251 * (1 - data.score); // Approx circumference
    // Simple arc update
    const angle = data.score * 180;
    // (Actual SVG logic is simplified here)
    
    // Update Badge
    decisionBadge.className = `decision-badge status-${data.action}`;
    decisionBadge.textContent = data.action.toUpperCase();
    
    // Update Metrics
    agentType.textContent = data.agent_type;
    confidence.textContent = (data.confidence * 100).toFixed(0) + '%';
    latencyDisplay.textContent = data.latency_ms.toFixed(1) + 'ms';
    riskLevel.textContent = data.risk_level.toUpperCase();
    rationaleText.textContent = data.rationale;

    // Real Stats update
    fetchStats();
}

async function fetchStats() {
    try {
        const response = await fetch(`${API_URL}/v1/stats`, {
            headers: { 'X-API-KEY': API_KEY }
        });
        const data = await response.json();
        if (data.total_sessions !== undefined) {
            document.getElementById('stat-total').textContent = data.total_sessions;
            document.getElementById('stat-blocks').textContent = data.decisions.BLOCK || 0;
            // Calculate avg latency from data if available, else use current session
            if (data.latency) {
                 document.getElementById('stat-latency').textContent = data.latency.toFixed(0) + 'ms';
            }
        }
    } catch (e) {
        console.error("Error fetching real stats:", e);
    }
}

// Bot Simulations
document.getElementById('sim-naive').addEventListener('click', () => simulateBot('naive'));
document.getElementById('sim-bezier').addEventListener('click', () => simulateBot('bezier'));
document.getElementById('sim-human').addEventListener('click', () => simulateBot('human'));

async function simulateBot(type) {
    path = [];
    sdk.events = []; // Clear current buffer
    
    const rect = canvas.getBoundingClientRect();
    const startX = 50;
    const startY = 50;
    const targetRect = target.getBoundingClientRect();
    const endX = (targetRect.left + targetRect.width/2) - rect.left;
    const endY = (targetRect.top + targetRect.height/2) - rect.top;
    
    if (type === 'naive') {
        await runNaivePath(startX, startY, endX, endY);
    } else if (type === 'bezier') {
        await runBezierPath(startX, startY, endX, endY);
    } else if (type === 'human') {
        await runHumanPath(startX, startY, endX, endY);
    }
    
    // Click target
    target.click();
}

/**
 * Simulations generate points and inject them directly into path and sdk.events
 */
async function runNaivePath(sx, sy, ex, ey) {
    const steps = 20;
    const dt = 16.6; // 60fps
    for (let i = 0; i <= steps; i++) {
        const t = i / steps;
        const x = sx + (ex - sx) * t;
        const y = sy + (ey - sy) * t;
        
        path.push({x, y});
        sdk.events.push({t: i * dt, ev: 'mm', x, y, b: 0, tgt: 'BODY'});
        draw();
        await new Promise(r => setTimeout(r, 10));
    }
}

async function runBezierPath(sx, sy, ex, ey) {
    const steps = 40;
    const cp1x = sx + (ex - sx) * 0.2;
    const cp1y = sy + (ey - sy) * 0.8;
    const cp2x = sx + (ex - sx) * 0.8;
    const cp2y = sy + (ey - sy) * 0.2;

    for (let i = 0; i <= steps; i++) {
        const t = i / steps;
        const x = Math.pow(1-t, 3)*sx + 3*Math.pow(1-t, 2)*t*cp1x + 3*(1-t)*Math.pow(t, 2)*cp2x + Math.pow(t, 3)*ex;
        const y = Math.pow(1-t, 3)*sy + 3*Math.pow(1-t, 2)*t*cp1y + 3*(1-t)*Math.pow(t, 2)*cp2y + Math.pow(t, 3)*ey;
        
        path.push({x, y});
        sdk.events.push({t: i * 20, ev: 'mm', x, y, b: 0, tgt: 'BODY'});
        draw();
        await new Promise(r => setTimeout(r, 10));
    }
}

async function runHumanPath(sx, sy, ex, ey) {
    // Very basic 'wobbly' path
    const steps = 50;
    for (let i = 0; i <= steps; i++) {
        const t = i / steps;
        let x = sx + (ex - sx) * t;
        let y = sy + (ey - sy) * t;
        
        // Add human jitter
        x += Math.sin(i * 0.5) * 2;
        y += Math.cos(i * 0.5) * 5;
        
        path.push({x, y});
        sdk.events.push({t: i * (20 + Math.random()*10), ev: 'mm', x, y, b: 0, tgt: 'BODY'});
        draw();
        await new Promise(r => setTimeout(r, 10));
    }
}

document.getElementById('clear-canvas').addEventListener('click', () => {
    path = [];
    sdk.events = [];
    draw();
});
// Initial load
fetchStats();
