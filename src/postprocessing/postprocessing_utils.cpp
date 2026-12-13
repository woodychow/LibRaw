/* -*- C++ -*-
 * Copyright 2019-2026 LibRaw LLC (info@libraw.org)
 *
 LibRaw is free software; you can redistribute it and/or modify
 it under the terms of the one of two licenses as you choose:

1. GNU LESSER GENERAL PUBLIC LICENSE version 2.1
   (See file LICENSE.LGPL provided in LibRaw distribution archive for details).

2. COMMON DEVELOPMENT AND DISTRIBUTION LICENSE (CDDL) Version 1.0
   (See file LICENSE.CDDL provided in LibRaw distribution archive for details).

 */

#include "../../internal/libraw_cxx_defs.h"

#define TBLN 65535

void LibRaw::exp_bef(float shift, float smooth)
{
  // params limits
  if (shift > 8)
    shift = 8;
  if (shift < 0.25)
    shift = 0.25;
  if (smooth < 0.0)
    smooth = 0.0;
  if (smooth > 1.0)
    smooth = 1.0;

  unsigned short *lut = (ushort *)malloc((TBLN + 1) * sizeof(unsigned short));

  if (shift <= 1.0)
  {
    for (int i = 0; i <= TBLN; i++)
      lut[i] = (unsigned short)((float)i * shift);
  }
  else
  {
    float x1, x2, y1, y2;

    float cstops = log(shift) / log(2.0f);
    float room = cstops * 2;
    float roomlin = powf(2.0f, room);
    x2 = (float)TBLN;
    x1 = (x2 + 1) / roomlin - 1;
    y1 = x1 * shift;
    y2 = x2 * (1 + (1 - smooth) * (shift - 1));
    float sq3x = powf(x1 * x1 * x2, 1.0f / 3.0f);
    float B = (y2 - y1 + shift * (3 * x1 - 3.0f * sq3x)) /
              (x2 + 2.0f * x1 - 3.0f * sq3x);
    float A = (shift - B) * 3.0f * powf(x1 * x1, 1.0f / 3.0f);
    float CC = y2 - A * powf(x2, 1.0f / 3.0f) - B * x2;
    for (int i = 0; i <= TBLN; i++)
    {
      float X = (float)i;
      float Y = A * powf(X, 1.0f / 3.0f) + B * X + CC;
      if (i < x1)
        lut[i] = (unsigned short)((float)i * shift);
      else
        lut[i] = Y < 0 ? 0 : (Y > TBLN ? TBLN : (unsigned short)(Y));
    }
  }
  for (int i = 0; i < S.height * S.width; i++)
  {
    imgdata.image[i][0] = lut[imgdata.image[i][0]];
    imgdata.image[i][1] = lut[imgdata.image[i][1]];
    imgdata.image[i][2] = lut[imgdata.image[i][2]];
    imgdata.image[i][3] = lut[imgdata.image[i][3]];
  }

  if (C.data_maximum <= TBLN)
    C.data_maximum = lut[C.data_maximum];
  if (C.maximum <= TBLN)
    C.maximum = lut[C.maximum];
  free(lut);
}

void LibRaw::convert_to_rgb_loop(float out_cam[3][4])
{
  int row, col, c;
  float out[3];
  ushort *img;
  memset(libraw_internal_data.output_data.histogram, 0,
         sizeof(int) * LIBRAW_HISTOGRAM_SIZE * 4);
#if defined(LIBRAW_USE_OPENMP)
  /* Rows in parallel: each pixel is converted on its own, and each thread counts its
     rows into its own histogram, summed afterwards (integer sums, so the histogram is
     the same). The buffers are allocated before the parallel region; if that fails,
     the serial loops below run instead. */
  {
    int nthreads = omp_get_max_threads();
    int ncolors = imgdata.idata.colors;
    int raw = libraw_internal_data.internal_output_params.raw_color;
    int nch = raw ? ncolors : (ncolors == 3 ? 3 : (ncolors == 4 ? 4 : 0));
    int(*locals)[4][LIBRAW_HISTOGRAM_SIZE] = NULL;
    if (nthreads > 1 && nch > 0 && nch <= 4)
      locals = (int(*)[4][LIBRAW_HISTOGRAM_SIZE])::calloc((size_t)nthreads * 4 * LIBRAW_HISTOGRAM_SIZE, sizeof(int));
    if (locals)
    {
      int nrows = S.height, ncols = S.width;
      ushort(*pix)[4] = imgdata.image;
      float(*m)[4] = out_cam;
#pragma omp parallel for schedule(static) num_threads(nthreads) default(none) shared(locals) firstprivate(nrows, ncols, ncolors, raw, pix, m)
      for (int r = 0; r < nrows; r++)
      {
        int(*h)[LIBRAW_HISTOGRAM_SIZE] = locals[omp_get_thread_num()];
        ushort *p = pix[(size_t)r * ncols];
        float o[3];
        if (raw)
        {
          for (int k = 0; k < ncols; k++, p += 4)
            for (int ch = 0; ch < ncolors; ch++)
              h[ch][p[ch] >> 3]++;
        }
        else if (ncolors == 3)
        {
          for (int k = 0; k < ncols; k++, p += 4)
          {
            o[0] = m[0][0] * p[0] + m[0][1] * p[1] + m[0][2] * p[2];
            o[1] = m[1][0] * p[0] + m[1][1] * p[1] + m[1][2] * p[2];
            o[2] = m[2][0] * p[0] + m[2][1] * p[1] + m[2][2] * p[2];
            p[0] = CLIP((int)o[0]);
            p[1] = CLIP((int)o[1]);
            p[2] = CLIP((int)o[2]);
            h[0][p[0] >> 3]++;
            h[1][p[1] >> 3]++;
            h[2][p[2] >> 3]++;
          }
        }
        else
        {
          for (int k = 0; k < ncols; k++, p += 4)
          {
            o[0] = m[0][0] * p[0] + m[0][1] * p[1] + m[0][2] * p[2] + m[0][3] * p[3];
            o[1] = m[1][0] * p[0] + m[1][1] * p[1] + m[1][2] * p[2] + m[1][3] * p[3];
            o[2] = m[2][0] * p[0] + m[2][1] * p[1] + m[2][2] * p[2] + m[2][3] * p[3];
            p[0] = CLIP((int)o[0]);
            p[1] = CLIP((int)o[1]);
            p[2] = CLIP((int)o[2]);
            h[0][p[0] >> 3]++;
            h[1][p[1] >> 3]++;
            h[2][p[2] >> 3]++;
            h[3][p[3] >> 3]++;
          }
        }
      }
      int(*hist)[LIBRAW_HISTOGRAM_SIZE] = libraw_internal_data.output_data.histogram;
      for (int t = 0; t < nthreads; t++)
        for (int ch = 0; ch < nch; ch++)
          for (int v = 0; v < LIBRAW_HISTOGRAM_SIZE; v++)
            hist[ch][v] += locals[t][ch][v];
      ::free(locals);
      return;
    }
  }
#endif
  if (libraw_internal_data.internal_output_params.raw_color)
  {
    for (img = imgdata.image[0], row = 0; row < S.height; row++)
    {
      for (col = 0; col < S.width; col++, img += 4)
      {
        for (c = 0; c < imgdata.idata.colors; c++)
        {
          libraw_internal_data.output_data.histogram[c][img[c] >> 3]++;
        }
      }
    }
  }
  else if (imgdata.idata.colors == 3)
  {
    for (img = imgdata.image[0], row = 0; row < S.height; row++)
    {
      for (col = 0; col < S.width; col++, img += 4)
      {
        out[0] = out_cam[0][0] * img[0] + out_cam[0][1] * img[1] +
                 out_cam[0][2] * img[2];
        out[1] = out_cam[1][0] * img[0] + out_cam[1][1] * img[1] +
                 out_cam[1][2] * img[2];
        out[2] = out_cam[2][0] * img[0] + out_cam[2][1] * img[1] +
                 out_cam[2][2] * img[2];
        img[0] = CLIP((int)out[0]);
        img[1] = CLIP((int)out[1]);
        img[2] = CLIP((int)out[2]);
        libraw_internal_data.output_data.histogram[0][img[0] >> 3]++;
        libraw_internal_data.output_data.histogram[1][img[1] >> 3]++;
        libraw_internal_data.output_data.histogram[2][img[2] >> 3]++;
      }
    }
  }
  else if (imgdata.idata.colors == 4)
  {
    for (img = imgdata.image[0], row = 0; row < S.height; row++)
    {
      for (col = 0; col < S.width; col++, img += 4)
      {
        out[0] = out_cam[0][0] * img[0] + out_cam[0][1] * img[1] +
                 out_cam[0][2] * img[2] + out_cam[0][3] * img[3];
        out[1] = out_cam[1][0] * img[0] + out_cam[1][1] * img[1] +
                 out_cam[1][2] * img[2] + out_cam[1][3] * img[3];
        out[2] = out_cam[2][0] * img[0] + out_cam[2][1] * img[1] +
                 out_cam[2][2] * img[2] + out_cam[2][3] * img[3];
        img[0] = CLIP((int)out[0]);
        img[1] = CLIP((int)out[1]);
        img[2] = CLIP((int)out[2]);
        libraw_internal_data.output_data.histogram[0][img[0] >> 3]++;
        libraw_internal_data.output_data.histogram[1][img[1] >> 3]++;
        libraw_internal_data.output_data.histogram[2][img[2] >> 3]++;
        libraw_internal_data.output_data.histogram[3][img[3] >> 3]++;
      }
    }
  }
}

void LibRaw::scale_colors_loop(float scale_mul[4])
{
  /* Row by row (i = row * iwidth + col), so each row can run in parallel. */
  int nrows = S.iheight, ncols = S.iwidth;
  ushort(*pix)[4] = imgdata.image;
  unsigned *cbl = C.cblack;
  float *sm = scale_mul;

  if (C.cblack[4] && C.cblack[5])
  {
#if defined(LIBRAW_USE_OPENMP)
#pragma omp parallel for schedule(static) default(none) firstprivate(nrows, ncols, pix, cbl, sm)
#endif
    for (int r = 0; r < nrows; r++)
    {
      const unsigned *cbl_row = &cbl[6 + ((unsigned)r % cbl[4]) * cbl[5]];
      ushort(*q)[4] = pix + (size_t)r * ncols;
      for (int col = 0; col < ncols; col++)
        for (unsigned c = 0; c < 4; c++)
        {
          int val;
          if (!(val = q[col][c])) continue;
          val -= cbl_row[(unsigned)col % cbl[5]];
          val -= cbl[c];
          val = int(val * sm[c]);
          q[col][c] = CLIP(val);
        }
    }
  }
  else if (C.cblack[0] || C.cblack[1] || C.cblack[2] || C.cblack[3])
  {
#if defined(LIBRAW_USE_OPENMP)
#pragma omp parallel for schedule(static) default(none) firstprivate(nrows, ncols, pix, cbl, sm)
#endif
    for (int r = 0; r < nrows; r++)
    {
      ushort(*q)[4] = pix + (size_t)r * ncols;
      for (int col = 0; col < ncols; col++)
        for (unsigned c = 0; c < 4; c++)
        {
          int val = q[col][c];
          if (!val) continue;
          val -= cbl[c];
          val = int(val * sm[c]);
          q[col][c] = CLIP(val);
        }
    }
  }
  else // BL is zero
  {
#if defined(LIBRAW_USE_OPENMP)
#pragma omp parallel for schedule(static) default(none) firstprivate(nrows, ncols, pix, sm)
#endif
    for (int r = 0; r < nrows; r++)
    {
      ushort(*q)[4] = pix + (size_t)r * ncols;
      for (int col = 0; col < ncols; col++)
        for (unsigned c = 0; c < 4; c++)
        {
          int val = q[col][c];
          val = int(val * sm[c]);
          q[col][c] = CLIP(val);
        }
    }
  }
}
