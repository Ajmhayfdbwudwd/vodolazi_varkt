import csv                                                    
import json                                                   
from pathlib import Path                                      
import numpy as np                                           
import matplotlib.pyplot as plt                               

#---------------------Константы---------------------

R = 600000.0                                                  #радиус Кербина, м
mu = 3.5316e12                                                #гравитационный параметр Кербина, м^3/с^2
omega = 2.0 * np.pi / 21549.425                               #скорость вращения рад/с
g0 = 9.80665                                                  #g м/с^2
R_MUN = 200000.0                                              # радиус Муны, м
MU_MUN = 6.51384e10                                           # гравитационный параметр Муны, м^3/с^2

T_SYNC = 265.0                                                # точка единственной синхронизации кинематики, с
T_END = 1100.0                                                # конец единого графика, с

folder = Path(__file__).parent                                # папка крипт

plt.rcParams["font.family"] = "DejaVu Sans"                   # шрифт с нормальной кириллицей
plt.rcParams["axes.edgecolor"] = "#222222"                    # тёмно-серый цвет осей
plt.rcParams["axes.linewidth"] = 0.9                          # толщина линий осей


def load_telemetry():                                         # ищем и грузим JSON телеметрии
    for name in ("luna3_telemetry_full.json", "luna3_telemetry_full_3.json"):
        path = folder / name                                  # полный путь к файлу
        if path.exists():                                     # если файл есть в папке
            with open(path, "r", encoding="utf-8") as f:      # открываем на чтение
                return json.load(f), name                     # отдаём список записей и имя файла
    raise FileNotFoundError("Не найден luna3_telemetry_full.json или luna3_telemetry_full_3.json")


def controls(row):                                            # силы управления и расход из строки лога
    pitch = np.radians(row["pitch"])                          # тангаж в радианах
    heading = np.radians(row["heading"])                      # курс в радианах
    thrust = row["thrust"]                                    # тяга двигателей, Н
    isp = row["average_specific_impulse"]                     # средний удельный импульс, с
    east = thrust * np.cos(pitch) * np.sin(heading)           # проекция тяги на восток
    up = thrust * np.sin(pitch)                               # проекция тяги вверх
    flow = thrust / (isp * g0) if thrust > 0 and isp > 0 else 0.0  # расход топлива, кг/с
    return np.array([east, up, row["drag"], flow], dtype=float)    # вектор сил и расхода


def motion(state, forces):                                    # правая часть уравнений во вращающейся СК
    x, Y, wx, wy, mass = state                                # координаты, относительная скорость, масса
    east, up, drag, flow = forces                             # тяга, сопротивление и расход
    r = np.hypot(x, Y)                                        # расстояние до центра Кербина
    w = np.hypot(wx, wy)                                      # модуль скорости относительно воздуха

    Tx = (east * Y + up * x) / r                              # проекция тяги на ось X
    Ty = (up * Y - east * x) / r                              # проекция тяги на ось Y

    Dx = drag * wx / w if w > 0 else 0.0                      # сопротивление воздуха по X
    Dy = drag * wy / w if w > 0 else 0.0                      # сопротивление воздуха по Y

    ax = (Tx - Dx) / mass - mu * x / r ** 3 - 2.0 * omega * wy + omega ** 2 * x  # ускорение по X (с Кориолисом)
    ay = (Ty - Dy) / mass - mu * Y / r ** 3 + 2.0 * omega * wx + omega ** 2 * Y  # ускорение по Y (с Кориолисом)
    return np.array([wx, wy, ax, ay, -flow], dtype=float)     # производные вектора состояния


def rk4(f, state, dt, start, end):                            # один шаг Рунге–Кутты 4-го порядка
    middle = (start + end) / 2.0                              # средние силы в середине шага
    k1 = f(state, start)                                      # наклон в начале шага
    k2 = f(state + k1 * dt / 2.0, middle)                     # наклон в середине по k1
    k3 = f(state + k2 * dt / 2.0, middle)                     # наклон в середине по k2
    k4 = f(state + k3 * dt, end)                              # наклон в конце шага
    return state + dt * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0 # состояние через время dt


def kinematics_from_telemetry(row, phi):                      # собираем только положение и скорость из KSP (без массы)
    rad = R + row["mean_altitude"]                            # радиус от центра Кербина, м
    x = rad * np.sin(phi)                                     # координата X при угловом сдвиге phi
    Y = rad * np.cos(phi)                                     # координата Y при угловом сдвиге phi
    vr = row["vertical_speed"]                                # радиальная (вертикальная) скорость, м/с
    vt = np.sqrt(max(0.0, row["orbit_speed"] ** 2 - vr ** 2)) # горизонтальная орбитальная скорость, м/с
    vx = vr * np.sin(phi) + vt * np.cos(phi)                  # инерциальная скорость по X
    vy = vr * np.cos(phi) - vt * np.sin(phi)                  # инерциальная скорость по Y
    wx = vx - omega * Y                                       # переводим скорость X во вращающуюся СК
    wy = vy + omega * x                                       # переводим скорость Y во вращающуюся СК
    return np.array([x, Y, wx, wy], dtype=float)              # возвращаем только кинематику, массу не трогаем


def integrate_with_sync(rows, d_lon, sync_idx, substeps=1):   # прогон 0..1100 с: синхронизируем только кинематику на 265 с
    state = np.array([0.0, R + rows[0]["mean_altitude"], 0.0, 0.0, rows[0]["mass"]], dtype=float)  # старт со стола
    history = [state.copy()]                                  # кладём первую точку в историю

    for i in range(1, len(rows)):                             # идём по всем записям телеметрии
        if i == sync_idx:                                     # ровно 1 раз после 265 с подхватываем положение и скорость
            state[:4] = kinematics_from_telemetry(rows[i], d_lon[i])  # обновляем x, Y, wx, wy; массу state[4] оставляем сквозной
            history.append(state.copy())                      # фиксируем точку синхронизации
            continue                                          # дальше снова считаем чисто своим RK4

        dt_full = rows[i]["time"] - rows[i - 1]["time"]       # шаг времени между строками лога
        start_full = controls(rows[i - 1])                    # силы в начале шага
        end_full = controls(rows[i])                          # силы в конце шага

        dt = dt_full / substeps                               # подшаг (1 или 2 для проверки сходимости)
        for s in range(substeps):                             # цикл по подшагам
            u0 = s / substeps                                 # доля начала подшага
            u1 = (s + 1) / substeps                           # доля конца подшага
            c0 = start_full + u0 * (end_full - start_full)    # интерполяция сил в начале подшага
            c1 = start_full + u1 * (end_full - start_full)    # интерполяция сил в конце подшага
            state = rk4(motion, state, dt, c0, c1)            # двигаем состояние методом RK4

        loss = rows[i - 1]["mass"] - rows[i]["mass"]          # падение массы в логе за шаг
        if loss > 150.0:                                      # скачок > 150 кг означает сброс ступени
            fuel = dt_full * (start_full[3] + end_full[3]) / 2.0  # сгоревшее за этот шаг топливо
            state[4] -= loss - fuel                           # вычитаем только сухую массу ступени

        history.append(state.copy())                          # сохраняем текущую точку

    return np.array(history)                                  # отдаём массив траектории


def orbit_params(x, Y, vx, vy, radius, gm):                   # расчёт перицентра и апоцентра орбиты
    r = np.hypot(x, Y)                                        # текущий радиус-вектор
    v = np.hypot(vx, vy)                                      # модуль инерциальной скорости
    energy = v ** 2 / 2.0 - gm / r                            # удельная орбитальная энергия
    L = abs(x * vy - Y * vx)                                  # момент импульса
    a = -gm / (2.0 * energy)                                  # большая полуось эллипса
    e = np.sqrt(max(0.0, 1.0 + 2.0 * energy * L ** 2 / gm ** 2))  # эксцентриситет
    hp = a * (1.0 - e) - radius                               # высота перицентра
    ha = a * (1.0 + e) - radius                               # высота апоцентра
    return hp, ha, e, energy                                  # возвращаем параметры


def gravity(state, gm):                                       # свободный полёт только под гравитацией
    X, Y, U, V = state                                        # координаты и скорости
    r = np.hypot(X, Y)                                        # расстояние до центра тела
    return np.array([U, V, -gm * X / r ** 3, -gm * Y / r ** 3], dtype=float)  # закон тяготения


def flyby(start_row, radius, gm, duration, dt=2.0):           # пролёт у Муны или возврат к Кербину
    h0 = start_row["mean_altitude"]                           # стартовая высота
    v0 = start_row["orbit_speed"]                             # стартовая скорость
    vr0 = start_row["vertical_speed"]                         # радиальная скорость
    vt0 = np.sqrt(max(0.0, v0 ** 2 - vr0 ** 2))               # поперечная скорость

    state = np.array([radius + h0, 0.0, vr0, vt0], dtype=float)  # стартовый вектор
    min_h = h0                                                # минимум высоты за пролёт
    elapsed = 0.0                                             # таймер
    while elapsed < duration:                                 # идём до конца пролёта
        step = min(dt, duration - elapsed)                    # не перескакиваем границу
        state = rk4(gravity, state, step, gm, gm)             # шаг RK4
        elapsed += step                                       # обновляем время
        cur_h = np.hypot(state[0], state[1]) - radius         # текущая высота
        min_h = min(min_h, cur_h)                             # обновляем минимум

    r0 = radius + h0                                          # стартовый радиус
    energy = v0 ** 2 / 2.0 - gm / r0                          # удельная энергия
    L = r0 * vt0                                              # момент импульса
    e = np.sqrt(max(0.0, 1.0 + 2.0 * energy * L ** 2 / gm ** 2))  # эксцентриситет гиперболы
    rp = L ** 2 / (gm * (1.0 + e))                            # радиус перицентра
    vp = np.sqrt(max(0.0, 2.0 * energy + 2.0 * gm / rp))      # скорость в перицентре
    return min_h / 1000.0, e, vp                              # минимум в км, e, vp


def calc_errors(model, game):                                 # ошибка в конце и нормированный RMSE
    m = np.asarray(model, dtype=float)                        # массив модели
    g = np.asarray(game, dtype=float)                         # массив KSP
    if abs(g[-1]) > 1e-6:                                     # защита от деления на ноль в вакууме
        end_pct = abs(m[-1] - g[-1]) / abs(g[-1]) * 100.0     # относительная ошибка в конце, %
    else:
        end_pct = 0.0 if abs(m[-1] - g[-1]) <= 1e-6 else np.nan  # оба нуля — считаем 0%
    rmse = float(np.sqrt(np.mean((m - g) ** 2)))              # среднеквадратичная ошибка
    max_g = float(np.max(np.abs(g)))                          # масштаб для нормировки
    rmse_pct = (rmse / max_g) * 100.0 if max_g > 0 else 0.0   # RMSE в процентах
    return end_pct, rmse, rmse_pct                            # отдаём три метрики


def style_axes(ax, xlabel, ylabel):                           # единый чистый стиль осей как в отчёте ВАРКТ
    ax.set_xlabel(xlabel, fontsize=11.5, color="#111111", labelpad=6)  # подпись оси X
    ax.set_ylabel(ylabel, fontsize=11.5, color="#111111", labelpad=6)  # подпись оси Y
    ax.tick_params(axis="both", labelsize=10.5, colors="#111111")      # шрифт цифр на осях
    ax.grid(True, color="#e6e6e6", linewidth=0.8)             # светлая фоновая сетка
    ax.set_axisbelow(True)                                    # сетка под кривыми
    ax.spines["top"].set_visible(False)                       # без верхней рамки
    ax.spines["right"].set_visible(False)                     # без правой рамки
    ax.margins(x=0.01)                                        # минимальный отступ по краям


def draw_pair(ax, x_model, y_model, x_game, y_game, xlabel, ylabel, sync_x=None, sync_t=None, loc="upper left", err_axis="y"):
    m_err, g_err = (x_model, x_game) if err_axis == "x" else (y_model, y_game)  # ось, по которой считаем ошибки
    end_pct, _, rmse_pct = calc_errors(m_err, g_err)          # считаем ошибки для шапки
    end_str = "—" if np.isnan(end_pct) else f"{end_pct:.2f}%" # форматируем процент

    ax.plot(x_game, y_game, color="#b83a32", linewidth=2.2, label="KSP — телеметрия")  # сплошная красная линия KSP
    ax.plot(                                                  # синяя пунктирная линия модели
        x_model,
        y_model,
        color="#1f618d",
        linewidth=2.0,
        linestyle="--",
        dashes=(5, 3),
        label="Математическая модель",
    )
    if sync_x is not None:                                    # вертикальная линия синхронизации кинематики
        lbl = f"Синхронизация кинематики ({sync_t:.0f} с)" if sync_t is not None else "Синхронизация кинематики"
        ax.axvline(sync_x, color="#7f8c8d", linestyle=":", linewidth=1.3, label=lbl)

    ax.set_title(f"Ошибка в конце: {end_str} | RMSE: {rmse_pct:.2f}%", fontsize=10, loc="right", color="#333333")  # ошибки сверху
    style_axes(ax, xlabel, ylabel)                            # стиль осей
    ax.legend(frameon=False, loc=loc, fontsize=10.0)          # легенда без рамки


def save_single_graph(filename, x_model, y_model, x_game, y_game, xlabel, ylabel, sync_x, sync_t, loc="upper left", err_axis="y"):
    fig, ax = plt.subplots(figsize=(9.2, 4.0), dpi=240)       # широкий формат под вставку в Word
    draw_pair(ax, x_model, y_model, x_game, y_game, xlabel, ylabel, sync_x, sync_t, loc, err_axis)  # рисуем кривые
    fig.tight_layout()                                        # плотные поля
    fig.savefig(folder / filename, dpi=240)                   # сохраняем PNG
    plt.close(fig)                                            # закрываем фигуру


def save_combined_grid(plots, sync_t):                        # сводный лист со всеми 6 графиками сразу
    fig, axes = plt.subplots(3, 2, figsize=(15.0, 11.0), dpi=220)  # сетка 3 на 2
    for ax, item in zip(axes.flat, plots):                    # идём по всем 6 графикам
        draw_pair(                                            # рисуем каждый в свою ячейку
            ax,
            item["xm"], item["ym"],
            item["xg"], item["yg"],
            item["xlabel"], item["ylabel"],
            item["sync_x"], sync_t,
            item["loc"], item["err_axis"],
        )
    fig.tight_layout(pad=1.6)                                 # отступы между графиками
    fig.savefig(folder / "graph_all_0_1100.png", dpi=220)     # сохраняем сводный лист
    plt.close(fig)                                            # освобождаем память


def save_mun_flyby_graph(start_row, radius, gm, duration, min_h_ksp_km, dt=2.0):  # схема пролёта у Муны
    h0 = start_row["mean_altitude"]                           # высота входа в SOI Муны
    v0 = start_row["orbit_speed"]                             # скорость входа
    vr0 = start_row["vertical_speed"]                         # радиальная скорость
    vt0 = np.sqrt(max(0.0, v0 ** 2 - vr0 ** 2))               # поперечная скорость

    state = np.array([radius + h0, 0.0, vr0, vt0], dtype=float)  # точка входа
    xs, ys = [state[0] / 1000.0], [state[1] / 1000.0]         # координаты гиперболы, км
    elapsed = 0.0                                             # таймер
    while elapsed < duration:                                 # интегрируем пролёт
        step = min(dt, duration - elapsed)                    # точный последний шаг
        state = rk4(gravity, state, step, gm, gm)             # шаг RK4
        elapsed += step                                       # двигаем время
        xs.append(state[0] / 1000.0)                          # копим X
        ys.append(state[1] / 1000.0)                          # копим Y

    xs_arr, ys_arr = np.array(xs), np.array(ys)               # в массивы
    r_arr = np.hypot(xs_arr, ys_arr)                          # расстояние до центра Муны
    peri_idx = int(np.argmin(r_arr))                          # индекс ближайшей точки
    min_h_calc_km = float(r_arr[peri_idx] - radius / 1000.0)  # расчётный перицентр, км
    err_pct = abs(min_h_calc_km - min_h_ksp_km) / min_h_ksp_km * 100.0 if min_h_ksp_km > 0 else 0.0  # ошибка, %

    fig, ax = plt.subplots(figsize=(7.6, 6.2), dpi=240)       # холст для схемы облёта
    theta = np.linspace(0.0, 2.0 * np.pi, 360)                # углы круга Муны
    mun_r_km = radius / 1000.0                                # радиус Муны, км
    ax.fill(mun_r_km * np.cos(theta), mun_r_km * np.sin(theta), color="#d5d8dc", alpha=0.8)  # заливка диска Муны
    ax.plot(mun_r_km * np.cos(theta), mun_r_km * np.sin(theta), color="#566573", linewidth=1.6, label="Муна (R = 200 км)")  # контур
    ax.plot(xs_arr, ys_arr, color="#1f618d", linewidth=2.0, linestyle="--", dashes=(5, 3), label="Математическая модель (RK4)")  # гипербола
    ax.scatter(                                               # точка перицентра
        [xs_arr[peri_idx]],
        [ys_arr[peri_idx]],
        color="#b83a32",
        s=36,
        zorder=5,
        label=f"Перицентр: {min_h_calc_km:.2f} км (KSP {min_h_ksp_km:.2f} км)",
    )
    ax.set_title(f"Ошибка по перицентру: {err_pct:.2f}%", fontsize=10, loc="right", color="#333333")  # ошибка сверху
    ax.set_aspect("equal", adjustable="datalim")              # равный масштаб, чтобы Муна не сплющилась
    style_axes(ax, "X, км", "Y, км")                          # стиль осей
    ax.legend(frameon=False, loc="upper right", fontsize=9.8) # легенда
    fig.tight_layout()                                        # плотные поля
    fig.savefig(folder / "graph7_mun_flyby.png", dpi=240)     # сохраняем PNG
    plt.close(fig)                                            # освобождаем память


def main():                                                   # главный сценарий
    raw, filename = load_telemetry()                          # загружаем лог KSP
    print(f"Загружен файл: {filename} (всего записей: {len(raw)})")  # печать имени файла

    rows = [r for r in raw if r.get("soi_body", "Kerbin") == "Kerbin" and r["time"] <= T_END]  # берём 0..1100 с у Кербина
    time = np.array([r["time"] for r in rows], dtype=float)   # массив времени, с
    height = np.array([r["mean_altitude"] for r in rows], dtype=float)         # высота KSP, м
    vertical_ksp = np.array([r["vertical_speed"] for r in rows], dtype=float)  # вертикальная скорость KSP
    orbit_ksp = np.array([r["orbit_speed"] for r in rows], dtype=float)        # орбитальная скорость KSP
    mass_ksp = np.array([r["mass"] for r in rows], dtype=float)                # масса KSP, кг
    lon = np.array([r["longitude"] for r in rows], dtype=float)                # долгота KSP, градусы

    lon_rad = np.unwrap(np.radians(lon))                      # разворачиваем долготу без скачков на +-180°
    d_lon = lon_rad - lon_rad[0]                              # угловое смещение на восток от старта, рад
    sync_idx = next((i for i, t in enumerate(time) if t >= T_SYNC), None)  # первая точка сразу после 265 с
    sync_t = time[sync_idx] if sync_idx is not None else None # точное время точки синхронизации

    history = integrate_with_sync(rows, d_lon, sync_idx, substeps=1)       # основной расчёт RK4
    history_half = integrate_with_sync(rows, d_lon, sync_idx, substeps=2)  # контроль половинным шагом

    x, Y, wx, wy, m = history.T                               # распаковываем траекторию расчёта
    r = np.hypot(x, Y)                                        # радиус от центра Кербина
    h = r - R                                                 # расчётная высота, м
    vx = wx + omega * Y                                       # инерциальная скорость X
    vy = wy - omega * x                                       # инерциальная скорость Y
    speed = np.hypot(vx, vy)                                  # модуль инерциальной скорости, м/с
    surface_speed = np.hypot(wx, wy)                          # скорость относительно поверхности, м/с
    east = R * np.unwrap(np.arctan2(x, Y))                    # расчётная дальность по поверхности, м
    east_ksp = R * d_lon                                      # дальность KSP по поверхности, м

    if all("surface_speed" in r for r in rows):               # если в логе есть surface_speed — берём прямо его
        surface_ksp = np.array([r["surface_speed"] for r in rows], dtype=float)
    else:                                                     # иначе точно пересчитываем из orbit и vertical
        vt_ksp = np.sqrt(np.maximum(0.0, orbit_ksp ** 2 - vertical_ksp ** 2))  # горизонтальная орбитальная скорость
        surface_ksp = np.hypot(vertical_ksp, vt_ksp - omega * (R + height))    # скорость относительно вращающегося Кербина

    q_calc = 0.5 * 1.225 * np.exp(-np.maximum(h, 0.0) / 5600.0) * (surface_speed ** 2) / 1000.0  # напор модели, кПа
    if all("dynamic_pressure" in r for r in rows):            # если в логе есть напор — берём из KSP
        q_ksp = np.array([r["dynamic_pressure"] for r in rows], dtype=float) / 1000.0
    else:                                                     # иначе оцениваем по той же экспоненциальной атмосфере
        q_ksp = 0.5 * 1.225 * np.exp(-np.maximum(height, 0.0) / 5600.0) * (surface_ksp ** 2) / 1000.0

    sync_range_km = east_ksp[sync_idx] / 1000.0 if sync_idx is not None else None  # дальность в точке синхронизации

    plots = [                                                 # параметры всех 6 единых графиков 0..1100 с
        {
            "file": "graph1_altitude_time.png",
            "xm": time, "ym": h / 1000.0,
            "xg": time, "yg": height / 1000.0,
            "xlabel": "Время после старта, с", "ylabel": "Высота, км",
            "sync_x": sync_t, "loc": "upper left", "err_axis": "y",
        },
        {
            "file": "graph2_altitude_range.png",
            "xm": east / 1000.0, "ym": h / 1000.0,
            "xg": east_ksp / 1000.0, "yg": height / 1000.0,
            "xlabel": "Дальность по поверхности, км", "ylabel": "Высота, км",
            "sync_x": sync_range_km, "loc": "upper left", "err_axis": "x",
        },
        {
            "file": "graph3_inertial_speed.png",
            "xm": time, "ym": speed,
            "xg": time, "yg": orbit_ksp,
            "xlabel": "Время после старта, с", "ylabel": "Инерциальная скорость, м/с",
            "sync_x": sync_t, "loc": "upper left", "err_axis": "y",
        },
        {
            "file": "graph4_surface_speed.png",
            "xm": time, "ym": surface_speed,
            "xg": time, "yg": surface_ksp,
            "xlabel": "Время после старта, с", "ylabel": "Скорость относительно поверхности, м/с",
            "sync_x": sync_t, "loc": "upper left", "err_axis": "y",
        },
        {
            "file": "graph5_dynamic_pressure.png",
            "xm": time, "ym": q_calc,
            "xg": time, "yg": q_ksp,
            "xlabel": "Время после старта, с", "ylabel": "Скоростной напор, кПа",
            "sync_x": sync_t, "loc": "upper right", "err_axis": "y",
        },
        {
            "file": "graph6_mass.png",
            "xm": time, "ym": m / 1000.0,
            "xg": time, "yg": mass_ksp / 1000.0,
            "xlabel": "Время после старта, с", "ylabel": "Масса аппарата, т",
            "sync_x": None, "loc": "upper right", "err_axis": "y",  # масса идёт непрерывно без синхронизации
        },
    ]

    for item in plots:                                        # сохраняем каждый график отдельным PNG
        save_single_graph(
            item["file"],
            item["xm"], item["ym"],
            item["xg"], item["yg"],
            item["xlabel"], item["ylabel"],
            item["sync_x"], sync_t,
            item["loc"], item["err_axis"],
        )
    save_combined_grid(plots, sync_t)                         # сохраняем все 6 на одном сводном листе

    with open(folder / "compare.csv", "w", newline="", encoding="utf-8") as f:  # сохраняем таблицу сравнения
        writer = csv.writer(f)                                # CSV-писатель
        writer.writerow([                                     # заголовки столбцов
            "time_s",
            "h_calc_km", "h_ksp_km",
            "range_calc_km", "range_ksp_km",
            "v_inertial_calc_ms", "v_inertial_ksp_ms",
            "v_surface_calc_ms", "v_surface_ksp_ms",
            "q_calc_kpa", "q_ksp_kpa",
            "m_calc_t", "m_ksp_t",
        ])
        for i in range(len(time)):                            # выгружаем каждую точку 0..1100 с
            writer.writerow([
                round(time[i], 3),
                round(h[i] / 1000.0, 4), round(height[i] / 1000.0, 4),
                round(east[i] / 1000.0, 4), round(east_ksp[i] / 1000.0, 4),
                round(speed[i], 3), round(orbit_ksp[i], 3),
                round(surface_speed[i], 3), round(surface_ksp[i], 3),
                round(q_calc[i], 4), round(q_ksp[i], 4),
                round(m[i] / 1000.0, 4), round(mass_ksp[i] / 1000.0, 4),
            ])

    hp_calc, ha_calc, _, _ = orbit_params(x[-1], Y[-1], vx[-1], vy[-1], R, mu)  # параметры орбиты в конце
    end_shift_cm = np.hypot(history[-1, 0] - history_half[-1, 0], history[-1, 1] - history_half[-1, 1]) * 100.0  # сдвиг RK4 в конце
    sync_label = f"синхронизация кинематики на t = {sync_t:.2f} с (масса сквозная)" if sync_t is not None else "без синхронизации"

    print(f"\n=== Единый прогон 0..{time[-1]:.2f} с ({len(rows)} записей, {sync_label}) ===")
    if sync_idx is not None and sync_idx > 1:                 # проверяем сходимость RK4 до и после синхронизации
        pre_shift_cm = np.hypot(history[sync_idx - 1, 0] - history_half[sync_idx - 1, 0], history[sync_idx - 1, 1] - history_half[sync_idx - 1, 1]) * 100.0
        print(f"Проверка деления шага пополам: до 265 с = {pre_shift_cm:.4f} см | в конце = {end_shift_cm:.4f} см")

    summary_rows = [                                          # метрики для сводки в консоль
        ("Высота", h / 1000.0, height / 1000.0, "км"),
        ("Дальность", east / 1000.0, east_ksp / 1000.0, "км"),
        ("Инерц. скорость", speed, orbit_ksp, "м/с"),
        ("Поверхн. скорость", surface_speed, surface_ksp, "м/с"),
        ("Скоростной напор", q_calc, q_ksp, "кПа"),
        ("Масса", m / 1000.0, mass_ksp / 1000.0, "т"),
    ]
    for label, m_vals, g_vals, unit in summary_rows:          # печатаем ошибки по каждому параметру
        end_pct, rmse, rmse_pct = calc_errors(m_vals, g_vals)
        end_str = "—" if np.isnan(end_pct) else f"{end_pct:.2f}%"
        print(
            f"{label:19s}: расчёт = {m_vals[-1]:.2f} {unit} | KSP = {g_vals[-1]:.2f} {unit} | "
            f"ошибка в конце = {end_str} | RMSE = {rmse:.2f} {unit} ({rmse_pct:.2f}%)"
        )

    print(f"Перицентр орбиты:   расчёт = {hp_calc / 1000:.2f} км | KSP = {rows[-1]['periapsis_altitude'] / 1000:.2f} км")
    print(f"Апоцентр орбиты:    расчёт = {ha_calc / 1000:.2f} км | KSP = {rows[-1]['apoapsis_altitude'] / 1000:.2f} км")

    mun_rows = [r for r in raw if r.get("soi_body") == "Mun"] # отбираем участок в сфере влияния Муны
    if not mun_rows:                                          # если Муны нет в файле — завершаем
        return

    back_rows = [r for r in raw if r.get("soi_body", "Kerbin") == "Kerbin" and r["time"] > mun_rows[-1]["time"]]  # обратный путь к Кербину
    with open(folder / "coast.csv", "w", newline="", encoding="utf-8") as f:  # сохраняем coast.csv
        writer = csv.writer(f)                                # CSV-писатель
        writer.writerow(["time_s", "mean_altitude_m", "orbit_speed_ms"])  # шапка
        for row in mun_rows + back_rows:                      # пишем Муну и возврат
            writer.writerow([round(row["time"], 3), round(row["mean_altitude"], 3), round(row["orbit_speed"], 3)])

    mun_start = next((r for r in mun_rows if r["time"] >= 14416.0), mun_rows[0])  # точка входа у Муны
    mun_duration = mun_rows[-1]["time"] - mun_start["time"]   # длительность пролёта
    mun_min_calc, mun_e, mun_vp = flyby(mun_start, R_MUN, MU_MUN, mun_duration, dt=2.0)  # расчёт гиперболы
    mun_min_ksp = min(r["mean_altitude"] for r in mun_rows) / 1000.0  # минимум в KSP
    save_mun_flyby_graph(mun_start, R_MUN, MU_MUN, mun_duration, mun_min_ksp, dt=2.0)    # сохраняем graph7

    print(f"\n=== Облёт Муны ===")                            # итоги по Муне
    print(f"e = {mun_e:.2f} | vp = {mun_vp:.1f} м/с | min h: расчёт = {mun_min_calc:.2f} км, KSP = {mun_min_ksp:.2f} км")

    if back_rows:                                             # если есть возврат — считаем и его
        back_start = back_rows[0]                             # точка входа обратно в SOI Кербина
        back_duration = back_rows[-1]["time"] - back_start["time"]  # длительность возврата
        back_min_calc, _, _ = flyby(back_start, R, mu, back_duration, dt=2.0)  # расчёт возврата
        back_min_ksp = min(r["mean_altitude"] for r in back_rows) / 1000.0     # минимум в KSP
        print(f"Возврат к Кербину: min h расчёт = {back_min_calc:.2f} км, KSP = {back_min_ksp:.2f} км")

    print("\nГотово! Сохранены graph1–graph6, graph_all_0_1100.png, graph7_mun_flyby.png, compare.csv и coast.csv.")


if __name__ == "__main__":                                    # точка входа при запуске скрипта
    main()                                                    # запуск
