                // Exclude decode and the two-token verification path.
                if (type == GGML_TYPE_MXFP4 && ids->ne[1] > 2 && ne00 % 64 == 0 &&
                        vec_dot_type == GGML_TYPE_Q8_0 && ir1 + 1 < MIN(iir1 + blck_1,ir1_end)) {
                    int r = PP_WIDTH == 3 && ir1 + 2 < MIN(iir1 + blck_1,ir1_end) ? 3 : 2;
                    const block_q8_0 * cols[3];
                    char * outputs[3];
                    float rows[3][16];
                    for (int j = 0; j < r; ++j) {
                        struct mmid_row_mapping mm = MMID_MATRIX_ROW(cur_a, ir1+j);
                        int64_t a = mm.i1 % ne11;
                        int64_t b = mm.i2;
                        cols[j] = (const block_q8_0 *) ((const char *) wdata +
                            (src1_cont || src1->type != vec_dot_type ? (a+b*ne11)*row_size : a*nb11+b*nb12));
                        outputs[j] = (char *) dst->data + mm.i1*nb1 + b*nb2 + iir0*nb0;
                    }
                    int len = MIN(iir0+blck_0,ir0_end)-iir0;
                    for (int k = 0; k < len; ++k) {
                        float tmp_row[3];
                        const block_mxfp4 * w = (const block_mxfp4 *) (src0_cur+(iir0+k)*nb01);
                        if (r == 3) pp_three(ne00,w,cols,tmp_row);
                        else pp_two(ne00,w,cols,tmp_row);
                        for (int j = 0; j < r; ++j) rows[j][k] = tmp_row[j];
                    }
                    for (int j = 0; j < r; ++j) from_float_dst(rows[j],outputs[j],len);
                    ir1 += r-1;
                    continue;
                }
