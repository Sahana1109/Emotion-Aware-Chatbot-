function getSavedUserId() {
    return localStorage.getItem('ea_user_id') || '';
}

function saveUserId(id) {
    if (id) localStorage.setItem('ea_user_id', id);
    else localStorage.removeItem('ea_user_id');
}

async function fetchDaily(date) {
    const user = getSavedUserId();
    const qparts = [];
    if (date) qparts.push(`date=${date}`);
    if (user) qparts.push(`user_id=${encodeURIComponent(user)}`);
    const q = qparts.length ? `?${qparts.join('&')}` : '';
    const res = await fetch(`/reports/daily${q}`);
    return res.json();
}

async function fetchMonthly(year, month) {
    const user = getSavedUserId();
    const q = user ? `?year=${year}&month=${month}&user_id=${encodeURIComponent(user)}` : `?year=${year}&month=${month}`;
    const res = await fetch(`/reports/monthly${q}`);
    return res.json();
}

async function purge(days) {
    const res = await fetch(`/reports/purge`, {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({days}),
    });
    return res.json();
}

let _dailyChart = null;
let _monthlyChart = null;

function renderPieChart(ctx, labels, values) {
    if (!ctx) return;
    if (_dailyChart) _dailyChart.destroy();
    _dailyChart = new Chart(ctx, {
        type: 'pie',
        data: {
            labels: labels,
            datasets: [{
                data: values,
                backgroundColor: labels.map((_, i) => `hsl(${(i*60)%360} 70% 60%)`),
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: true,
            aspectRatio: 2.2,
            plugins: {
                legend: { position: 'top' }
            }
        }
    });
}

function renderBarChart(ctx, labels, values) {
    if (!ctx) return;
    if (_monthlyChart) _monthlyChart.destroy();
    _monthlyChart = new Chart(ctx, {
        type: 'bar',
        data: {
            labels: labels,
            datasets: [{
                label: 'Count',
                data: values,
                backgroundColor: 'rgba(54,162,235,0.8)'
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: true,
            aspectRatio: 2.5,
            scales: {
                y: { beginAtZero: true }
            },
            plugins: { legend: { display: true, position: 'top' } }
        }
    });
}

window.addEventListener('load', () => {
    const userIdInput = document.getElementById('report-user-id');
    const saveBtn = document.getElementById('save-user-id');
    const loadDailyBtn = document.getElementById('load-daily');
    const dateInput = document.getElementById('report-date');
    const dailyCtx = document.getElementById('daily-chart').getContext('2d');
    const loadMonthlyBtn = document.getElementById('load-monthly');
    const yearInput = document.getElementById('report-year');
    const monthInput = document.getElementById('report-month');
    const monthlyCtx = document.getElementById('monthly-chart').getContext('2d');
    const purgeBtn = document.getElementById('purge-button');
    const purgeDays = document.getElementById('purge-days');

    userIdInput.value = getSavedUserId();
    saveBtn.addEventListener('click', () => {
        saveUserId(userIdInput.value.trim());
        alert('User ID saved');
    });

    loadDailyBtn.addEventListener('click', async () => {
        const d = dateInput.value || '';
        const data = await fetchDaily(d);
        if (data.error) { alert(data.error); return; }
        const labels = Object.keys(data.distribution || {});
        const values = labels.map(k => data.distribution[k]);
        renderPieChart(dailyCtx, labels, values);
    });

    loadMonthlyBtn.addEventListener('click', async () => {
        const y = parseInt(yearInput.value, 10);
        const m = parseInt(monthInput.value, 10);
        const data = await fetchMonthly(y, m);
        if (data.error) { alert(data.error); return; }
        const labels = Object.keys(data.distribution || {});
        const values = labels.map(k => data.distribution[k]);
        renderBarChart(monthlyCtx, labels, values);
    });

    purgeBtn.addEventListener('click', async () => {
        const days = parseInt(purgeDays.value, 10) || 365;
        if (!confirm(`Purge records older than ${days} days? This cannot be undone.`)) return;
        const result = await purge(days);
        if (result.error) alert(result.error); else alert(JSON.stringify(result));
    });
});
