"""Проверка экспортированных файлов, тесты и визуальное сравнение."""
from pathlib import Path
import argparse

import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

from main import read_depth, mesh, normals

BASE = Path(__file__).resolve().parent


def read_obj(path):
    vertices, faces, normal = [], [], []
    for line in path.read_text().splitlines():
        p = line.split()
        if not p:
            continue
        if p[0] == 'v':
            vertices.append([float(x) for x in p[1:]])
        elif p[0] == 'vn':
            normal.append([float(x) for x in p[1:]])
        elif p[0] == 'f':
            faces.append([int(x.split('/')[0])-1 for x in p[1:]])
    return np.array(vertices), np.array(faces), np.array(normal)


def read_ply(path):
    lines = path.read_text().splitlines()
    h = lines.index('end_header')
    nv = int(next(x.split()[-1] for x in lines[:h] if x.startswith('element vertex ')))
    nf = int(next(x.split()[-1] for x in lines[:h] if x.startswith('element face ')))
    data = np.array([list(map(float, s.split())) for s in lines[h+1:h+1+nv]])
    faces = np.array([list(map(int, s.split()[1:])) for s in lines[h+1+nv:]])
    assert len(faces) == nf
    return data[:, :3], faces, data[:, 3:]


def read_stl(path):
    positions, fn = [], []
    for line in path.read_text().splitlines():
        p = line.split()
        if p[:1] == ['vertex']:
            positions.append([float(x) for x in p[1:]])
        elif p[:2] == ['facet', 'normal']:
            fn.append([float(x) for x in p[2:]])
    return np.array(positions).reshape(-1, 3, 3), np.array(fn)


def verify():
    d = read_depth(BASE / 'data/DepthMap_3.dat')
    v, f = mesh(d)
    fn, vn = normals(v, f)
    for reader, ext in [(read_obj, 'obj'), (read_ply, 'ply')]:
        v2, f2, n2 = reader(BASE / f'output/surface.{ext}')
        np.testing.assert_allclose(v2, v, atol=1e-6)
        np.testing.assert_array_equal(f2, f)
        np.testing.assert_allclose(n2, vn, atol=1e-6)
        print(f'{ext.upper()}: {len(v2)} вершин, {len(f2)} граней; геометрия совпадает')
    t, n = read_stl(BASE / 'output/surface.stl')
    np.testing.assert_allclose(t, v[f], atol=1e-6)
    np.testing.assert_allclose(n, fn, atol=1e-6)
    print(f'STL: {len(t)} граней; геометрия и нормали совпадают')
    # Тесты регулярной сетки, нулевой глубины и направления нормалей.
    vf, ff = mesh(np.ones((2, 2)))
    assert len(vf) == 4 and len(ff) == 2
    np.testing.assert_allclose(normals(vf, ff)[0], [[0, 0, 1]] * 2)
    vm, fm = mesh(np.array([[0., 1.], [1., 1.]]))
    assert len(vm) == 3 and len(fm) == 1
    rgb = []
    for model in ('lambert', 'phong', 'oren_nayar'):
        im = Image.open(BASE / f'output/{model}.bmp')
        assert im.format == 'BMP' and im.size == (720, 640) and im.mode == 'RGB'
        rgb.append(np.asarray(im))
    assert all(not np.array_equal(a,b) for i,a in enumerate(rgb) for b in rgb[i+1:])
    print('Тесты плоской сетки, нулевой глубины и BMP: пройдены')
    return d, *read_obj(BASE / 'output/surface.obj')[:2]


def visualize(depth, v, f, show=False):
    """Матplotlib: карта глубины и оболочка, прочитанная обратно из OBJ."""
    fig = plt.figure(figsize=(11, 5))
    fig.subplots_adjust(left=.07, right=.89, bottom=.12, top=.91, wspace=.28)
    ax = fig.add_subplot(121)
    im = ax.imshow(depth, cmap='viridis')
    ax.set(title='Исходная карта глубины', xlabel='Столбец', ylabel='Строка')
    fig.colorbar(im, ax=ax, shrink=.75, label='Глубина')
    ax = fig.add_subplot(122, projection='3d')
    ax.plot_trisurf(v[:,0], v[:,1], v[:,2], triangles=f, cmap='viridis_r',
                    linewidth=0.09, edgecolor='#2a3e55', antialiased=True)
    ax.set(title='Оболочка, прочитанная из OBJ', xlabel='X', ylabel='Y', zlabel='Z')
    ax.view_init(elev=27, azim=-55)
    ax.set_box_aspect(np.ptp(v, axis=0))
    fig.savefig(BASE / 'output/mesh_check.png', dpi=180)
    # Отдельный каркас в проекции XY с точной связностью треугольников.
    fig2, ax2 = plt.subplots(figsize=(6, 6), layout='constrained')
    ax2.triplot(v[:, 0], v[:, 1], f, color='#224d76', lw=.18)
    ax2.set(title='Триангуляция OBJ в плоскости XY', xlabel='X', ylabel='Y', aspect='equal')
    fig2.savefig(BASE / 'output/wireframe.png', dpi=180)
    if show:
        plt.show()
    else:
        plt.close('all')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--show', action='store_true', help='Открыть окна проверки')
    args = parser.parse_args()
    visualize(*verify(), show=args.show)
