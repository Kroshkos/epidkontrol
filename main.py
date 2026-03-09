import json
import os
import sys
from datetime import datetime
from pathlib import Path
from math import sqrt, log
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import flet as ft
from flet.matplotlib_chart import MatplotlibChart

# ---------- Константы и вспомогательные функции ----------
R_TABLE = [
    (10, 0.216), (20, 0.327), (30, 0.398), (40, 0.441), (50, 0.481),
    (60, 0.512), (70, 0.532), (80, 0.553), (90, 0.574), (100, 0.594),
    (120, 0.690), (150, 0.870), (200, 0.890), (250, 0.900)
]

MONTH_DAYS = {
    'Ноябрь': 30, 'Декабрь': 31, 'Январь': 31, 'Февраль': 28,
    'Март': 31, 'Апрель': 30, 'Май': 31, 'Июнь': 30,
    'Июль': 31, 'Август': 31, 'Сентябрь': 30, 'Октябрь': 31
}

MONTH_DPRIME = {
    'Ноябрь': 11, 'Декабрь': 12, 'Январь': 1, 'Февраль': 2,
    'Март': 3, 'Апрель': 4, 'Май': 5, 'Июнь': 6,
    'Июль': 7, 'Август': 8, 'Сентябрь': 9, 'Октябрь': 10
}

MONTHS_ORDER = ['Ноябрь', 'Декабрь', 'Январь', 'Февраль', 'Март', 'Апрель',
                'Май', 'Июнь', 'Июль', 'Август', 'Сентябрь', 'Октябрь']

def get_r(sum_cases):
    if sum_cases <= R_TABLE[0][0]:
        return R_TABLE[0][1]
    if sum_cases >= R_TABLE[-1][0]:
        return R_TABLE[-1][1]
    for i in range(1, len(R_TABLE)):
        if sum_cases <= R_TABLE[i][0]:
            x1, y1 = R_TABLE[i-1]
            x2, y2 = R_TABLE[i]
            return y1 + (y2 - y1) * (sum_cases - x1) / (x2 - x1)
    return R_TABLE[-1][1]

def load_poisson_table():
    poisson_data = [
        (0.02, 0.04, 0, 1), (0.06, 0.10, 1, 1), (0.11, 0.14, 1, 1),
        (0.15, 0.19, 1, 2), (0.20, 0.39, 1, 2), (0.40, 0.69, 2, 3),
        (0.70, 0.84, 2, 4), (0.86, 1.19, 3, 4), (1.20, 1.39, 3, 5),
        (1.40, 1.59, 4, 5), (1.60, 1.99, 4, 6), (2.00, 2.19, 5, 6),
        (2.20, 2.79, 5, 7), (2.80, 3.19, 6, 8), (3.20, 3.39, 6, 9),
        (3.40, 3.79, 7, 9), (3.80, 3.99, 7, 10), (4.00, 4.39, 8, 10),
        (4.40, 4.79, 8, 11), (4.80, 5.19, 9, 11), (5.20, 5.59, 9, 12),
        (5.60, 5.99, 10, 12), (6.00, 6.39, 10, 13), (6.40, 6.99, 11, 14),
        (7.00, 7.99, 12, 15), (8.00, 8.49, 13, 16), (8.50, 9.49, 14, 17),
        (9.50, 9.99, 15, 18), (10.00, 10.49, 15, 19), (10.50, 10.99, 16, 20),
        (11.00, 11.49, 17, 20), (11.50, 11.99, 17, 21), (12.00, 12.49, 18, 22),
        (12.50, 12.99, 19, 22), (13.00, 13.49, 19, 23), (13.50, 14.49, 20, 24),
        (14.50, 14.99, 21, 25), (15.00, 15.99, 22, 26), (16.00, 16.99, 23, 27),
        (17.00, 17.99, 24, 28), (18.00, 18.99, 25, 30), (19.00, 19.99, 26, 30),
        (20.00, 20.99, 28, 32), (21.00, 21.99, 29, 34), (22.00, 22.99, 30, 35),
        (23.00, 23.99, 31, 36), (24.00, 24.99, 32, 37), (25.00, 25.99, 33, 39)
    ]
    def get_ky(M, confidence=0.95):
        ky_col_idx = 2 if confidence == 0.95 else 3
        for lo, hi, ky95, ky99 in poisson_data:
            if lo <= M <= hi:
                return ky95 if confidence == 0.95 else ky99
        if M < poisson_data[0][0]:
            return poisson_data[0][2] if confidence == 0.95 else poisson_data[0][3]
        else:
            return poisson_data[-1][2] if confidence == 0.95 else poisson_data[-1][3]
    return get_ky

poisson_func = load_poisson_table()

def calculate_month_params(month, data_series):
    n_years = len(data_series)
    sum_cases = data_series.sum()
    mean_cases = sum_cases / n_years
    r = get_r(sum_cases)
    M = mean_cases / r
    if M <= 25:
        Ky = poisson_func(M, confidence=0.95)
        method = 'таблица'
    else:
        Ky = (M - 0.5) + 1.645 * sqrt(M)
        method = 'формула'
    L = log(Ky / M)
    N = MONTH_DAYS[month]
    a = 2.197 / L
    b = ((Ky - M) / L) / N
    K1_1 = a + b
    K1_2 = a + b * N
    K2_1 = -a + b
    K2_2 = -a + b * N
    return {
        'месяц': month,
        'дней': N,
        "d'": MONTH_DPRIME[month],
        'Σ': round(sum_cases, 1),
        'x̅': round(mean_cases, 3),
        'r': round(r, 3),
        'M': round(M, 3),
        'Ky': round(Ky, 3),
        'метод Ky': method,
        'L': round(L, 6),
        'a': round(a, 4),
        'b': round(b, 4),
        'K1-1': round(K1_1, 3),
        'K1-2': round(K1_2, 3),
        'K2-1': round(K2_1, 3),
        'K2-2': round(K2_2, 3)
    }

def calculate_all_params(df):
    results = {}
    for month in MONTHS_ORDER:
        results[month] = calculate_month_params(month, df[month])
    return results

def load_data_from_excel(file_path):
    df_raw = pd.read_excel(file_path, sheet_name=0, header=None)
    data = df_raw.iloc[1:8, 1:13].copy()
    data.columns = MONTHS_ORDER
    years = df_raw.iloc[1:8, 0].values
    data.insert(0, 'Год', years)
    return data

# ---------- Состояние приложения ----------
STATE_FILE = "app_state.json"

class AppState:
    def __init__(self):
        self.params = {}
        self.operational = {}
        self.current_file = None
        self.license_accepted = False
        self.load()

    def load(self):
        if os.path.exists(STATE_FILE):
            try:
                with open(STATE_FILE, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                self.params = data.get('params', {})
                self.operational = data.get('operational', {})
                self.current_file = data.get('current_file')
                self.license_accepted = data.get('license_accepted', False)
            except:
                pass

    def save(self):
        with open(STATE_FILE, 'w', encoding='utf-8') as f:
            json.dump({
                'params': self.params,
                'operational': self.operational,
                'current_file': self.current_file,
                'license_accepted': self.license_accepted
            }, f, ensure_ascii=False, indent=2)

    def update_params(self, new_params, file_path=None):
        self.params = new_params
        if file_path:
            self.current_file = file_path
        self.save()

    def set_current_file(self, file_path):
        self.current_file = file_path
        self.save()

    def clear_operational(self, month=None):
        if month is None:
            self.operational = {}
        else:
            self.operational.pop(month, None)
        self.save()

    def update_operational_month(self, month, day_values):
        self.operational[month] = {str(k): v for k, v in day_values.items()}
        self.save()

    def add_operational_day(self, month, day, value):
        if month not in self.operational:
            self.operational[month] = {}
        self.operational[month][str(day)] = value
        self.save()

    def get_operational_cumulative(self, month):
        if month not in self.operational:
            return {}
        days_values = self.operational[month]
        sorted_days = sorted(map(int, days_values.keys()))
        cum = 0
        cum_dict = {}
        for d in sorted_days:
            cum += days_values[str(d)]
            cum_dict[d] = cum
        return cum_dict

# ---------- Текст лицензии ----------
LICENSE_TEXT = """
ЛИЦЕНЗИОННОЕ СОГЛАШЕНИЕ


Copyright (c) 2026 Коршунов Константин Сергеевич

НАСТОЯЩАЯ ЛИЦЕНЗИЯ РАЗРЕШАЕТ ИСПОЛЬЗОВАНИЕ ПРОГРАММНОГО ОБЕСПЕЧЕНИЯ ТОЛЬКО НА УСЛОВИЯХ, ИЗЛОЖЕННЫХ НИЖЕ.

Настоящим предоставляется бесплатное разрешение любому лицу, получающему копию
данного программного обеспечения и связанных с ним файлов документации (далее — "Программное обеспечение"),
использовать Программное обеспечение при соблюдении следующих условий:

1.  Ограничение цели использования.  
    Программное обеспечение может использоваться, копироваться, изменяться, объединяться, публиковаться
    и распространяться **исключительно в некоммерческих целях**.  
    Под некоммерческими целями понимается любое использование, не направленное прямо или косвенно
    на извлечение прибыли или получение коммерческой выгоды, включая, но не ограничиваясь:
    *   использование в личных, образовательных или научных целях;
    *   использование в некоммерческих организациях;
    *   использование в рамках проектов с открытым исходным кодом, не связанных с коммерческой деятельностью.
    **Запрещается продажа** копий Программного обеспечения или его частей, а также использование
    Программного обеспечения в коммерческих продуктах или услугах.

2.  Указание изменений.  
    При распространении изменённых (модифицированных) версий Программного обеспечения вы обязаны
    предоставить получателям явный и доступный список внесённых изменений, включая описание
    сути изменений и дату их внесения. Это требование не распространяется на изменения,
    сделанные исключительно для личного использования.

3.  Патентное уведомление.
    Программное обеспечение является запатентованным. Использование Программного обеспечения
    в соответствии с условиями настоящей лицензии подразумевает предоставление вам неисключительной,
    безотзывной (на время действия патента) патентной лицензии на использование Программного
    обеспечения исключительно в тех пределах, которые разрешены настоящей лицензией. Любое
    использование за пределами предоставленных прав может повлечь нарушение патентных прав.

4.  Применимое право и разрешение споров.
    Настоящая лицензия регулируется законодательством Российской Федерации. Все споры,
    возникающие из настоящей лицензии или в связи с ней, подлежат рассмотрению в суде
    по месту нахождения автора (правообладателя) Программного обеспечения.

5.  Совместимость с другими лицензиями.
    Программное обеспечение может распространяться вместе с программами или компонентами,
    подпадающими под действие иных лицензий, только при условии, что такие комбинации не нарушают
    ограничений настоящей лицензии. Вы не имеете права перелицензировать Программное обеспечение
    на условиях других лицензий без предварительного письменного согласия правообладателя.
    Если иная лицензия содержит требования, противоречащие настоящей лицензии, преимущественную
    силу имеют условия настоящей лицензии.

6.  Сохранение уведомлений.
    Указанное выше уведомление об авторских правах, патентное уведомление и текст данной лицензии
    должны быть включены во все копии или значительные части Программного обеспечения.

7.  Отказ от гарантий и ограничение ответственности.
    ПРОГРАММНОЕ ОБЕСПЕЧЕНИЕ ПРЕДОСТАВЛЯЕТСЯ «КАК ЕСТЬ», БЕЗ КАКИХ-ЛИБО ГАРАНТИЙ, ЯВНЫХ ИЛИ ПОДРАЗУМЕВАЕМЫХ,
    ВКЛЮЧАЯ, НО НЕ ОГРАНИЧИВАЯСЬ, ГАРАНТИЯМИ ТОВАРНОЙ ПРИГОДНОСТИ, СООТВЕТСТВИЯ ПО ЕГО КОНКРЕТНОМУ НАЗНАЧЕНИЮ
    И ОТСУТСТВИЯ НАРУШЕНИЯ ПРАВ. НИ В КАКОМ СЛУЧАЕ АВТОРЫ ИЛИ ПРАВООБЛАДАТЕЛИ НЕ НЕСУТ ОТВЕТСТВЕННОСТИ
    ПО КАКИМ-ЛИБО ИСКАМ, ЗА УЩЕРБ ИЛИ ПО ИНЫМ ТРЕБОВАНИЯМ, В ТОМ ЧИСЛЕ, ПРИ ДЕЙСТВИИ КОНТРАКТА,
    ДЕЛИКТЕ ИЛИ ИНОЙ СИТУАЦИИ, ВОЗНИКШИМ ИЗ-ЗА ИСПОЛЬЗОВАНИЯ ПРОГРАММНОГО ОБЕСПЕЧЕНИЯ ИЛИ ИНЫХ ДЕЙСТВИЙ
    С ПРОГРАММНЫМ ОБЕСПЕЧЕНИЕМ.
"""

# ---------- View с лицензией ----------
def create_license_view(page, on_accept):
    return ft.View(
        "/license",
        controls=[
            ft.Container(
                expand=True,
                padding=20,
                content=ft.Column([
                    ft.Text("Лицензионное соглашение", size=24, weight="bold"),
                    ft.Container(
                        content=ft.Text(LICENSE_TEXT, selectable=True),
                        height=400,
                        border=ft.border.all(1, ft.Colors.GREY_400),
                        padding=10,
                        expand=True,
                    ),
                    ft.Row([
                        ft.FilledButton("Согласен", on_click=lambda _: on_accept()),
                    ], alignment=ft.MainAxisAlignment.END),
                ], horizontal_alignment=ft.CrossAxisAlignment.CENTER),
            )
        ],
        vertical_alignment=ft.MainAxisAlignment.CENTER,
        horizontal_alignment=ft.CrossAxisAlignment.CENTER,
    )

# ---------- Основной View ----------
def create_main_view(page: ft.Page, state: AppState) -> ft.View:
    # --- Внутренние функции (notify, confirm_dialog, etc.) ---
    def notify(text, error=False):
        page.snack_bar = ft.SnackBar(
            ft.Text(text),
            bgcolor=ft.Colors.RED_400 if error else ft.Colors.GREEN_400
        )
        page.snack_bar.open = True
        page.update()

    def confirm_dialog(title, message, yes_callback):
        dlg = ft.AlertDialog(
            modal=True,
            title=ft.Text(title),
            content=ft.Text(message),
            actions=[
                ft.TextButton("Нет", on_click=lambda e: close_dlg()),
                ft.TextButton("Да", on_click=lambda e: (close_dlg(), yes_callback())),
            ],
            actions_alignment=ft.MainAxisAlignment.END,
        )
        page.dialog = dlg
        dlg.open = True
        page.update()

        def close_dlg():
            dlg.open = False
            page.update()

    # --- File Pickers ---
    file_picker = ft.FilePicker()
    export_excel_picker = ft.FilePicker()
    export_image_picker = ft.FilePicker()
    export_oper_picker = ft.FilePicker()
    page.overlay.append(file_picker)
    page.overlay.append(export_excel_picker)
    page.overlay.append(export_image_picker)
    page.overlay.append(export_oper_picker)

    selected_file = ft.Text("Файл не выбран")
    current_file_indicator = ft.Text("", size=12, color=ft.Colors.GREY_700)

    def on_file_result(e: ft.FilePickerResultEvent):
        if e.files:
            btn_calculate.data = e.files[0].path
            selected_file.value = f"Выбран файл: {e.files[0].name}"
            btn_calculate.disabled = False
            page.update()

    file_picker.on_result = on_file_result

    btn_upload = ft.ElevatedButton(
        "Выбрать Excel",
        icon=ft.Icons.UPLOAD_FILE,
        on_click=lambda _: file_picker.pick_files(
            allow_multiple=False,
            allowed_extensions=["xlsx", "xls"]
        )
    )

    btn_calculate = ft.FilledButton(
        "Рассчитать параметры",
        icon=ft.Icons.CALCULATE,
        disabled=True
    )

    content_area = ft.Container(expand=True)

    def change_view(index):
        nav.selected_index = index  # синхронизируем выделение
        if index == 0:
            content_area.content = upload_view
        elif index == 1:
            content_area.content = params_view
            update_params_table()
        elif index == 2:
            content_area.content = operational_view
            # Автоматически выбираем первый месяц, если ещё не выбран
            if not month_dd.value and state.params:
                month_dd.value = MONTHS_ORDER[0]
            if month_dd.value and month_dd.value in state.params:
                rebuild_month_input(month_dd.value)
                build_chart(month_dd.value)
        elif index == 3:
            content_area.content = about_view
        page.update()

    nav = ft.NavigationRail(
        selected_index=0,
        label_type=ft.NavigationRailLabelType.ALL,
        on_change=lambda e: change_view(e.control.selected_index),
        destinations=[
            ft.NavigationRailDestination(icon=ft.Icons.UPLOAD_FILE, label="Загрузка"),
            ft.NavigationRailDestination(icon=ft.Icons.TABLE_CHART, label="Параметры"),
            ft.NavigationRailDestination(icon=ft.Icons.SHOW_CHART, label="Учёт"),
            ft.NavigationRailDestination(icon=ft.Icons.INFO, label="Об авторе"),
        ],
    )

    nav_container = ft.Container(
        content=nav,
        width=100,
    )

    def calculate(e):
        try:
            new_file = btn_calculate.data
            df = load_data_from_excel(new_file)
            new_params = calculate_all_params(df)

            if state.operational and state.current_file != new_file:
                def do_clear():
                    state.clear_operational()
                    state.update_params(new_params, new_file)
                    notify("Параметры обновлены, оперативные данные очищены")
                    update_params_table()
                    change_view(1)

                def do_keep():
                    state.update_params(new_params, new_file)
                    notify("Параметры обновлены, оперативные данные сохранены")
                    update_params_table()
                    change_view(1)

                confirm_dialog(
                    "Смена файла",
                    "Оперативные данные относятся к предыдущему файлу. Очистить их?",
                    do_clear
                )
                btn_calculate.data = new_file
                return
            else:
                state.update_params(new_params, new_file)
                notify("Расчёт успешно выполнен")
                update_params_table()
                change_view(1)

        except Exception as ex:
            notify(f"Ошибка: {ex}", error=True)

    btn_calculate.on_click = calculate

    def update_file_indicator():
        if state.current_file:
            current_file_indicator.value = f"Текущий файл: {os.path.basename(state.current_file)}"
        else:
            current_file_indicator.value = ""
        page.update()

    update_file_indicator()

    upload_view = ft.Card(
        content=ft.Container(
            padding=20,
            content=ft.Column([
                ft.Text("Загрузка исторических данных", size=20, weight="bold"),
                ft.Row([btn_upload, selected_file]),
                btn_calculate,
                current_file_indicator,
            ])
        )
    )

    params_table = ft.DataTable(columns=[])

    def update_params_table():
        if not state.params:
            params_view.content = ft.Container(
                padding=20,
                content=ft.Column([
                    ft.Text("Нет рассчитанных параметров", size=16),
                    current_file_indicator,
                ])
            )
            page.update()
            return

        columns = [
            ft.DataColumn(ft.Text("Месяц")),
            ft.DataColumn(ft.Text("Σ")),
            ft.DataColumn(ft.Text("x̅")),
            ft.DataColumn(ft.Text("r")),
            ft.DataColumn(ft.Text("M")),
            ft.DataColumn(ft.Text("Ky")),
            ft.DataColumn(ft.Text("L")),
            ft.DataColumn(ft.Text("a")),
            ft.DataColumn(ft.Text("b")),
            ft.DataColumn(ft.Text("K1-1")),
            ft.DataColumn(ft.Text("K1-2")),
            ft.DataColumn(ft.Text("K2-1")),
            ft.DataColumn(ft.Text("K2-2")),
        ]
        params_table.columns = columns

        rows = []
        for m in MONTHS_ORDER:
            p = state.params[m]
            rows.append(ft.DataRow(cells=[
                ft.DataCell(ft.Text(m)),
                ft.DataCell(ft.Text(str(p["Σ"]))),
                ft.DataCell(ft.Text(str(p["x̅"]))),
                ft.DataCell(ft.Text(str(p["r"]))),
                ft.DataCell(ft.Text(str(p["M"]))),
                ft.DataCell(ft.Text(str(p["Ky"]))),
                ft.DataCell(ft.Text(str(p["L"]))),
                ft.DataCell(ft.Text(str(p["a"]))),
                ft.DataCell(ft.Text(str(p["b"]))),
                ft.DataCell(ft.Text(str(p["K1-1"]))),
                ft.DataCell(ft.Text(str(p["K1-2"]))),
                ft.DataCell(ft.Text(str(p["K2-1"]))),
                ft.DataCell(ft.Text(str(p["K2-2"]))),
            ]))
        params_table.rows = rows

        params_view.content = ft.Container(
            padding=20,
            content=ft.Column([
                ft.Row([
                    ft.Text("Контрольные параметры", size=20, weight="bold"),
                    ft.FilledButton("Экспорт в Excel", on_click=export_params_to_excel, icon=ft.Icons.SAVE),
                ], alignment=ft.MainAxisAlignment.SPACE_BETWEEN),
                current_file_indicator,
                ft.Column([params_table], scroll=ft.ScrollMode.AUTO, expand=True),
            ])
        )
        page.update()

    params_view = ft.Card(
        content=ft.Container(
            padding=20,
            content=ft.Column([
                ft.Text("Контрольные параметры", size=20, weight="bold"),
                current_file_indicator,
                ft.Container(ft.Text("Загрузите данные")),
            ])
        )
    )

    month_dd = ft.Dropdown(
        label="Месяц",
        options=[ft.dropdown.Option(m) for m in MONTHS_ORDER],
        width=200,
        on_change=lambda e: (rebuild_month_input(e.control.value), build_chart(e.control.value))
    )

    month_input_container = ft.Column(scroll=ft.ScrollMode.AUTO)
    chart_container = ft.Container(height=400)

    current_fig = None

    def rebuild_month_input(month):
        if month not in state.params:
            month_input_container.controls = [ft.Text("Сначала рассчитайте параметры для этого месяца")]
            page.update()
            return

        N = state.params[month]["дней"]
        existing = state.operational.get(month, {})

        rows = []
        days_in_row = 15
        for i in range(0, N, days_in_row):
            row_controls = []
            for d in range(i+1, min(i+days_in_row, N)+1):
                tf = ft.TextField(
                    label=str(d),
                    width=70,
                    height=70,
                    text_align=ft.TextAlign.CENTER,
                    value=str(existing.get(str(d), "")),
                    keyboard_type=ft.KeyboardType.NUMBER,
                )
                row_controls.append(tf)
            rows.append(ft.Row(row_controls, alignment=ft.MainAxisAlignment.CENTER))
        month_input_container.controls = rows
        page.update()

    def save_month_data(e):
        month = month_dd.value
        if not month or month not in state.params:
            notify("Выберите месяц", error=True)
            return
        N = state.params[month]["дней"]
        day_values = {}
        try:
            for row in month_input_container.controls:
                for tf in row.controls:
                    day = int(tf.label)
                    val = tf.value.strip()
                    if val:
                        day_values[day] = int(val)
            state.update_operational_month(month, day_values)
            notify(f"Данные за {month} сохранены")
            build_chart(month)  # перестроить график
            page.update()       # дополнительное обновление (на всякий случай)
        except Exception as ex:
            notify(f"Ошибка ввода: {ex}", error=True)

    def clear_month_data(e):
        month = month_dd.value
        if not month:
            return
        state.clear_operational(month)
        rebuild_month_input(month)
        build_chart(month)
        notify(f"Данные за {month} очищены")

    def build_chart(month):
        nonlocal current_fig
        if month not in state.params:
            return
        try:
            p = state.params[month]
            N = p["дней"]
            if N <= 1:
                return
            days = list(range(1, N + 1))
            K1 = [p["K1-1"] + (p["K1-2"] - p["K1-1"]) * (d-1)/(N-1) for d in days]
            K2 = [p["K2-1"] + (p["K2-2"] - p["K2-1"]) * (d-1)/(N-1) for d in days]
            cum = state.get_operational_cumulative(month)
            d_sorted = sorted(cum.keys())
            v_sorted = [cum[d] for d in d_sorted]

            plt.close("all")
            fig, ax = plt.subplots(figsize=(10,5))
            ax.plot(days, K1, label="Верхний предел (K1)", color="red")
            ax.plot(days, K2, label="Нижний предел (K2)", color="blue")
            if d_sorted:
                ax.plot(d_sorted, v_sorted, marker="o", linestyle="-", label="Накопленные случаи", color="green")
            ax.set_xlabel("День месяца")
            ax.set_ylabel("Накопленные случаи")
            ax.set_title(f"Оперативный контроль – {month}")
            ax.legend()
            ax.grid(True)
            
            chart_container.content = MatplotlibChart(fig, expand=True)
            chart_container.update()  # принудительное обновление
            current_fig = fig
        except Exception as ex:
            print(f"Ошибка при построении графика: {ex}")
            notify(f"Ошибка графика: {ex}", error=True)
        finally:
            page.update()

    def export_params_to_excel(e):
        if not state.params:
            notify("Нет параметров для экспорта", error=True)
            return
        export_excel_picker.save_file(
            allowed_extensions=["xlsx"],
            file_name="parameters.xlsx"
        )

    def on_export_excel_result(e: ft.FilePickerResultEvent):
        if not e.path:
            return
        path = e.path
        try:
            rows = []
            for month in MONTHS_ORDER:
                p = state.params[month]
                rows.append({
                    'Месяц': month,
                    'Σ': p['Σ'],
                    'x̅': p['x̅'],
                    'r': p['r'],
                    'M': p['M'],
                    'Ky': p['Ky'],
                    'L': p['L'],
                    'a': p['a'],
                    'b': p['b'],
                    'K1-1': p['K1-1'],
                    'K1-2': p['K1-2'],
                    'K2-1': p['K2-1'],
                    'K2-2': p['K2-2'],
                })
            df_params = pd.DataFrame(rows)

            with pd.ExcelWriter(path, engine='openpyxl') as writer:
                df_params.to_excel(writer, sheet_name='Параметры', index=False)

                if state.operational:
                    oper_data = []
                    for month, days in state.operational.items():
                        for day_str, val in days.items():
                            oper_data.append({
                                'Месяц': month,
                                'День': int(day_str),
                                'Случаи': val
                            })
                    if oper_data:
                        df_oper = pd.DataFrame(oper_data)
                        df_oper.to_excel(writer, sheet_name='Оперативные данные', index=False)

            notify(f"Данные сохранены в {os.path.basename(path)}")
        except Exception as ex:
            notify(f"Ошибка при сохранении Excel: {ex}", error=True)

    export_excel_picker.on_result = on_export_excel_result

    def export_chart(e):
        if current_fig is None:
            notify("Сначала постройте график", error=True)
            return
        export_image_picker.save_file(
            allowed_extensions=["png", "jpg", "jpeg", "pdf", "svg"],
            file_name="chart.png"
        )

    def on_export_image_result(e: ft.FilePickerResultEvent):
        if not e.path:
            return
        path = e.path
        try:
            current_fig.savefig(path, dpi=300, bbox_inches='tight')
            notify(f"График сохранён в {os.path.basename(path)}")
        except Exception as ex:
            notify(f"Ошибка при сохранении графика: {ex}", error=True)

    export_image_picker.on_result = on_export_image_result

    def on_export_oper_result(e: ft.FilePickerResultEvent):
        if not e.path:
            return
        path = e.path
        try:
            oper_data = []
            for month, days in state.operational.items():
                for day_str, val in days.items():
                    oper_data.append({
                        'Месяц': month,
                        'День': int(day_str),
                        'Случаи': val
                    })
            if not oper_data:
                notify("Нет данных", error=True)
                return
            df_oper = pd.DataFrame(oper_data)
            df_oper.to_excel(path, index=False, engine='openpyxl')
            notify(f"Оперативные данные сохранены в {os.path.basename(path)}")
        except Exception as ex:
            notify(f"Ошибка: {ex}", error=True)

    export_oper_picker.on_result = on_export_oper_result

    def export_operational(e):
        if not state.operational:
            notify("Нет оперативных данных", error=True)
            return
        export_oper_picker.save_file(
            allowed_extensions=["xlsx"],
            file_name="operational_data.xlsx"
        )

    operational_view = ft.Card(
        content=ft.Container(
            padding=20,
            content=ft.Column([
                ft.Text("Оперативный учёт", size=20, weight="bold"),
                current_file_indicator,
                ft.Row([
                    month_dd,
                    ft.FilledButton("Сохранить месяц", on_click=save_month_data),
                    ft.FilledButton("Очистить месяц", on_click=clear_month_data, icon=ft.Icons.DELETE),
                    ft.FilledButton("Экспорт графика", on_click=export_chart, icon=ft.Icons.IMAGE),
                    ft.FilledButton("Экспорт оперативных данных", on_click=export_operational, icon=ft.Icons.SAVE),
                ], wrap=True),
                month_input_container,
                ft.Divider(),
                chart_container,
            ])
        )
    )

    def show_license_from_about(e):
        try:
            # Создаём диалог
            dlg = ft.AlertDialog(
                modal=True,  # Делаем модальным
                title=ft.Text("Лицензионное соглашение"),
                content=ft.Container(
                    content=ft.Column([
                        ft.Text(LICENSE_TEXT, selectable=True),
                    ], scroll=ft.ScrollMode.AUTO),
                    height=400,
                    width=600,
                ),
                actions=[
                    ft.TextButton(
                        "Закрыть",
                        on_click=lambda _: (setattr(dlg, 'open', False), page.update())
                    )
                ],
            )
            # Добавляем диалог в overlay и открываем
            page.overlay.append(dlg)
            dlg.open = True
            page.update()
        except Exception as ex:
            # Выводим ошибку в консоль (для отладки)
            print(f"Ошибка при открытии лицензии: {ex}")
            # Также можно показать SnackBar
            page.snack_bar = ft.SnackBar(ft.Text(f"Ошибка: {ex}"), bgcolor=ft.Colors.RED_400)
            page.snack_bar.open = True
            page.update()

    about_view = ft.Card(
        content=ft.Container(
            padding=20,
            content=ft.Column([
                ft.Text("Об авторе", size=20, weight="bold"),
                ft.Text("Разработчик: Коршунов Константин Сергеевич", size=16),
                ft.Text("Версия программы: 1.0", size=16),
                ft.Text("Год создания: 2026", size=16),
                ft.Text("Контакт: korshunov_project@mail.ru", size=16),
                ft.Divider(),
                ft.Text("Программа предназначена для оперативного учёта заболеваемости",
                        size=14, italic=True, color=ft.Colors.GREY_700),
                ft.ElevatedButton("Лицензия", on_click=show_license_from_about, icon=ft.Icons.INFO),
            ], spacing=10, horizontal_alignment=ft.CrossAxisAlignment.START)
        )
    )

    if state.params:
        update_params_table()
        update_file_indicator()

    return ft.View(
        "/",
        controls=[
            ft.Row([
                nav_container,
                ft.VerticalDivider(width=1),
                content_area
            ], expand=True)
        ],
        padding=20,
    )

def main(page: ft.Page):
    page.title = "Оперативный учёт заболеваемости v1.0"
    page.theme_mode = ft.ThemeMode.SYSTEM
    page.window_width = 1300
    page.window_height = 900

    state = AppState()

    def on_accept():
        state.license_accepted = True
        state.save()
        page.views.clear()
        page.views.append(create_main_view(page, state))
        page.go("/")
        page.update()

    if not state.license_accepted:
        page.views.append(create_license_view(page, on_accept))
    else:
        page.views.append(create_main_view(page, state))

    page.update()

ft.app(target=main)