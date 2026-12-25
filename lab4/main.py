"""ЛР 4, вариант 3: карта глубины, триангуляция, экспорт, BMP."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image


def unit(v):
    """Нормализация векторов (нулевые остаются нулевыми)."""
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def read_depth(path):
    """Два little-endian double: Height, Width; затем значения построчно."""
    data = np.fromfile(path, dtype='<f8')
    if len(data) < 2:
        raise ValueError('Нет заголовка карты')
    h, w = data[:2]
    if not (np.isfinite(h) and np.isfinite(w) and h > 1 and w > 1
            and h == int(h) and w == int(w)):
        raise ValueError('Некорректная размерность')
    h, w = int(h), int(w)
    if len(data) != 2 + h * w or not np.isfinite(data[2:]).all():
        raise ValueError('Некорректный объём или значения карты')
    return data[2:].reshape(h, w)


def mesh(depth, step=1.0, depth_scale=1.0):
    """Регулярная сетка: X вправо, Y вверх, Z к наблюдателю."""
    if step <= 0 or depth_scale <= 0:
        raise ValueError('Масштабы должны быть положительными')
    h, w = depth.shape
    y, x = np.indices(depth.shape)
    vertices = np.stack((x * step, -y * step, -depth * depth_scale), -1)
    valid = depth != 0
    idx = np.full((h, w), -1, dtype=int)
    idx[valid] = np.arange(valid.sum())
    a, b = idx[:-1, :-1], idx[:-1, 1:]
    c, d = idx[1:, :-1], idx[1:, 1:]
    faces = np.concatenate([np.stack((a, c, b), -1).reshape(-1, 3),
                            np.stack((b, c, d), -1).reshape(-1, 3)])
    faces = faces[(faces >= 0).all(axis=1)]
    if not len(faces):
        raise ValueError('Недостаточно соседних ненулевых точек')
    return vertices[valid], faces


def normals(vertices, faces):
    """Векторное произведение и усреднение с весом площади."""
    p = vertices[faces]
    cross = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    vertex = np.zeros_like(vertices)
    for k in range(3):
        np.add.at(vertex, faces[:, k], cross)
    return unit(cross), unit(vertex)


def export_mesh(path, fmt, vertices, faces, face_normals, vertex_normals):
    """ASCII OBJ (с нормалями), PLY и STL; без сторонних экспортёров."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='ascii', newline='\n') as f:
        if fmt == 'obj':
            f.write('# Lab 4: depth-map mesh\n')
            for v in vertices:
                f.write('v %.9g %.9g %.9g\n' % tuple(v))
            for n in vertex_normals:
                f.write('vn %.9g %.9g %.9g\n' % tuple(n))
            for a, b, c in faces + 1:
                f.write(f'f {a}//{a} {b}//{b} {c}//{c}\n')
        elif fmt == 'ply':
            f.write('ply\nformat ascii 1.0\n')
            f.write(f'element vertex {len(vertices)}\n')
            for name in ('x', 'y', 'z', 'nx', 'ny', 'nz'):
                f.write(f'property float {name}\n')
            f.write(f'element face {len(faces)}\n')
            f.write('property list uchar int vertex_indices\nend_header\n')
            for v, n in zip(vertices, vertex_normals):
                f.write(' '.join(f'{x:.9g}' for x in (*v, *n)) + '\n')
            for face in faces:
                f.write('3 %d %d %d\n' % tuple(face))
        elif fmt == 'stl':
            f.write('solid depthmap\n')
            for face, n in zip(faces, face_normals):
                f.write('  facet normal %.9g %.9g %.9g\n' % tuple(n))
                f.write('    outer loop\n')
                for k in face:
                    f.write('      vertex %.9g %.9g %.9g\n' % tuple(vertices[k]))
                f.write('    endloop\n  endfacet\n')
            f.write('endsolid depthmap\n')
        else:
            raise ValueError(f'Неизвестный формат: {fmt}')


def shade(n, l, v, model, light):
    """Интенсивность для массива единичных нормалей."""
    n = unit(n)
    nl = np.clip(n @ l, 0, 1)
    nv = np.clip(n @ v, 0, 1)
    kd = model['diffuse']
    spec = np.zeros_like(nl)
    if model['name'] == 'lambert':
        diffuse = kd * nl
    elif model['name'] == 'phong':
        r = 2 * nl[:, None] * n - l
        spec = model['specular'] * np.maximum(r @ v, 0) ** model['shininess']
        spec *= (nl > 0) & (nv > 0)
        diffuse = kd * nl
    elif model['name'] == 'oren_nayar':
        sigma = np.deg2rad(model['roughness_deg'])
        sigma2 = sigma ** 2
        a = 1 - 0.5 * sigma2 / (sigma2 + 0.33)
        b = 0.45 * sigma2 / (sigma2 + 0.09)
        theta_i, theta_r = np.arccos(nl), np.arccos(nv)
        alpha = np.maximum(theta_i, theta_r)
        beta = np.minimum(theta_i, theta_r)
        lp, vp = l - nl[:, None] * n, v - nv[:, None] * n
        cos_phi = np.maximum(np.sum(unit(lp) * unit(vp), axis=1), 0)
        diffuse = kd * nl * (a + b * cos_phi * np.sin(alpha)
                            * np.tan(np.minimum(beta, np.pi / 2 - 1e-6)))
    else:
        raise ValueError('Неизвестная модель отражения')
    color = np.asarray(model['color'], float)
    lc = np.asarray(light['color'], float)
    rgb = model['ambient'] * color + light['intensity'] * lc * (
        diffuse[:, None] * color + spec[:, None])
    return np.uint8(np.round(np.clip(rgb, 0, 1) * 255))


def project(vertices, camera):
    """Ортографическая проекция с автоматическим вписыванием в кадр."""
    v = unit(np.asarray(camera['direction'], float))
    if not np.any(v):
        raise ValueError('Нулевое направление камеры')
    up = np.array([0., 1., 0.])
    if abs(up @ v) > 0.99:
        up = np.array([1., 0., 0.])
    right = unit(np.cross(up, v))
    up = np.cross(v, right)
    centered = vertices - (vertices.min(0) + vertices.max(0)) / 2
    xyz = centered @ np.stack((right, up, v), axis=1)
    w, h = camera['width'], camera['height']
    span = np.maximum(np.ptp(xyz[:, :2], axis=0), 1e-9)
    scale = 0.88 * min((w - 1) / span[0], (h - 1) / span[1])
    mid = (xyz[:, :2].min(0) + xyz[:, :2].max(0)) / 2
    xyz[:, 0] = (xyz[:, 0] - mid[0]) * scale + (w - 1) / 2
    xyz[:, 1] = -(xyz[:, 1] - mid[1]) * scale + (h - 1) / 2
    return xyz, v


def render(vertices, faces, vertex_normals, cfg):
    """Растеризация треугольников, Z-буфер и попиксельное освещение."""
    camera, light, model = cfg['camera'], cfg['light'], cfg['reflection_model']
    w, h = camera['width'], camera['height']
    if w < 2 or h < 2:
        raise ValueError('Недопустимый размер изображения')
    p, v = project(vertices, camera)
    l = unit(np.asarray(light['direction'], float))
    if not np.any(l):
        raise ValueError('Нулевое направление света')
    zbuf = np.full((h, w), -np.inf)
    image = np.empty((h, w, 3), dtype=np.uint8)
    image[:] = camera['background']
    for face in faces:
        a, b, c = p[face]
        xmin = max(0, int(np.floor(min(a[0], b[0], c[0]))))
        xmax = min(w - 1, int(np.ceil(max(a[0], b[0], c[0]))))
        ymin = max(0, int(np.floor(min(a[1], b[1], c[1]))))
        ymax = min(h - 1, int(np.ceil(max(a[1], b[1], c[1]))))
        if xmin > xmax or ymin > ymax:
            continue
        yy, xx = np.mgrid[ymin:ymax + 1, xmin:xmax + 1]
        den = (b[1]-c[1])*(a[0]-c[0]) + (c[0]-b[0])*(a[1]-c[1])
        if abs(den) < 1e-12:
            continue
        u = ((b[1]-c[1])*(xx-c[0]) + (c[0]-b[0])*(yy-c[1])) / den
        t = ((c[1]-a[1])*(xx-c[0]) + (a[0]-c[0])*(yy-c[1])) / den
        s = 1 - u - t
        z = u*a[2] + t*b[2] + s*c[2]
        visible = (np.minimum(np.minimum(u, t), s) >= -1e-9)
        visible &= z > zbuf[yy, xx]
        if not visible.any():
            continue
        yi, xi = yy[visible], xx[visible]
        weights = np.stack((u[visible], t[visible], s[visible]), axis=1)
        n = weights @ vertex_normals[face]
        image[yi, xi] = shade(n, l, v, model, light)
        zbuf[yi, xi] = z[visible]
    return Image.fromarray(image)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config', nargs='?', default='config.json')
    args = parser.parse_args()
    path = Path(args.config).resolve()
    cfg = json.loads(path.read_text(encoding='utf-8'))
    base = path.parent
    depth = read_depth(base / cfg['input']['file_name'])
    vertices, faces = mesh(depth, cfg['input']['step'], cfg['input']['depth_scale'])
    fn, vn = normals(vertices, faces)
    output = cfg['output']
    export_mesh(base / output['file_name'], output['format'], vertices, faces, fn, vn)
    image = render(vertices, faces, vn, cfg)
    bmp = base / output['image_name']
    bmp.parent.mkdir(parents=True, exist_ok=True)
    image.save(bmp, format='BMP')
    print(f'Карта: {depth.shape[0]} x {depth.shape[1]}')
    print(f'Вершин: {len(vertices)}, треугольников: {len(faces)}')
    print(f'Модель: {cfg["reflection_model"]["name"]}; {bmp.name}; {output["file_name"]}')


if __name__ == '__main__':
    main()
