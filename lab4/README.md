# Лабораторная работа № 4 — вариант 3

**Дисциплина:** Моделирование трехмерных сцен и виртуальная реальность.
**Тема:** Формирование изображения трехмерной поверхности.

Python 3: чтение исходной карты глубины, триангуляция, усреднение нормалей,
ортографическая растеризация с Z-буфером, модели Ламберта, Фонга и Орена–Найара.
Экспорт: ASCII OBJ, PLY, STL. Вывод: 24-битный BMP.

## Запуск

В терминале из этой папки:

```bash
python -m pip install -r requirements.txt
python main.py config.json
python main.py config_phong.json
python main.py config_oren_nayar.json
python verify.py
```

Команда `python verify.py --show` дополнительно открывает два окна Matplotlib
для визуальной проверки карты глубины, считанной из OBJ оболочки и её связности.
Скрипт проверяет обратное чтение всех трёх форматов и создаёт
`output/mesh_check.png`, `output/wireframe.png`.

## Исходные данные

`data/DepthMap_3.dat` — файл варианта 3 из [папки DepthMaps1-20](https://drive.google.com/drive/folders/1E3lGVPOJKUlh9sHKpekYLlx2LLPx94LO).
В заголовке два 64-битных little-endian числа double (Height, Width);
затем Height × Width значений double построчно. Размер карты 68 × 68.
Нулевая глубина исключается из оболочки. Для выбора другой карты
измените `input.file_name`.

## Параметры JSON

- `input`: имя DAT, шаг регулярной сетки и масштаб глубины.
- `output`: имя файла-оболочки, формат (`obj`, `ply`, `stl`), имя BMP.
- `reflection_model`: имя (`lambert`, `phong`, `oren_nayar`); цвет RGB [0,1];
  коэффициенты фонового, диффузного и зеркального отражения,
  показатель блеска и шероховатость в градусах.
- `light`: направление от поверхности к источнику, цвет RGB [0,1], интенсивность.
- `camera`: направление от объекта к наблюдателю, размеры BMP, фон RGB [0,255].
- Пути файлов отсчитываются относительно файла JSON.

Формат экспорта и модель отражения независимы: параметры можно комбинировать.

## Результаты

| Модель | Настройки | Изображение | Экспорт |
|---|---|---|---|
| Ламберт | config.json | output/lambert.bmp | output/surface.obj |
| Фонг | config_phong.json | output/phong.bmp | output/surface.ply |
| Орен–Найар | config_oren_nayar.json | output/oren_nayar.bmp | output/surface.stl |

4624 вершины, 8978 треугольников. Оболочка открытая, как исходная карта.
Размер изображения 720 × 640. Для сохранения вывода проверки выполните `python verify.py > output/verification.txt`.
