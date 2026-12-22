#pragma once
#include <mlx/c/mlx.h>
#include <assert.h>

#include <stdio.h>
#include <string.h>
#include <stdint.h>

#define SCALAR(type,suffix,dt) do { \
    type input=(type)7,output=(type)0; \
    mlx_array value=mlx_array_new_data(&input,(int[]){1},1,dt); \
    assert(mlx_array_itemsize(value)==sizeof(input) && mlx_dtype_size(dt)==sizeof(input)); \
    assert(mlx_array_strides(value)[0]==1); \
    assert(mlx_array_item_##suffix(&output,value)==0); \
    assert(memcmp(&input,&output,sizeof(input))==0); \
    assert(memcmp(&input,mlx_array_data_##suffix(value),sizeof(input))==0); \
    assert(mlx_array_free(value)==0); \
} while(0)

static void scalar_and_container_checks(void) {
    SCALAR(bool,bool,MLX_BOOL);
    SCALAR(float,float32,MLX_FLOAT32);
    SCALAR(bfloat16_t,bfloat16,MLX_BFLOAT16);
    SCALAR(float16_t,float16,MLX_FLOAT16);
    SCALAR(int8_t,int8,MLX_INT8);
    SCALAR(int16_t,int16,MLX_INT16);
    SCALAR(int32_t,int32,MLX_INT32);
    SCALAR(int64_t,int64,MLX_INT64);
    SCALAR(uint8_t,uint8,MLX_UINT8);
    SCALAR(uint16_t,uint16,MLX_UINT16);
    SCALAR(uint32_t,uint32,MLX_UINT32);
    SCALAR(uint64_t,uint64,MLX_UINT64);

    mlx_array a=mlx_array_new_bool(false),b=mlx_array_new_float32(2),c=mlx_array_new();
    assert(mlx_array_set_int(&a,7)==0 && mlx_array_data_int32(a)[0]==7);
    assert(mlx_array_set_bool(&a,true)==0 && mlx_array_data_bool(a)[0]);
    assert(mlx_array_set_float(&a,3)==0 && mlx_array_data_float32(a)[0]==3);
    assert(mlx_array_set_float32(&a,4)==0 && mlx_array_data_float32(a)[0]==4);
    assert(mlx_array_set_data(&a,(float[]){5},(int[]){1},1,MLX_FLOAT32)==0);
    mlx_map_string_to_array m=mlx_map_string_to_array_new();
    assert(mlx_map_string_to_array_insert(m,"a",a)==0);
    assert(mlx_map_string_to_array_get(&c,m,"a")==0);
    assert(mlx_map_string_to_array_free(m)==0 && mlx_array_data_float32(c)[0]==5);
    mlx_vector_array v=mlx_vector_array_new_data(&a,1);
    assert(mlx_vector_array_append_value(v,b)==0 && mlx_vector_array_size(v)==2);
    assert(mlx_vector_array_free(v)==0);
    v=mlx_vector_array_new_value(c);
    assert(mlx_vector_array_size(v)==1 && mlx_vector_array_free(v)==0);
    assert(mlx_array_free(a)==0 && mlx_array_free(b)==0 && mlx_array_free(c)==0);
    mlx_string str=mlx_string_new_data("test"), dst=mlx_string_new();
    assert(mlx_string_set(&dst,str)==0 && mlx_string_free(str)==0);
    assert(!strcmp(mlx_string_data(dst),"test"));
    assert(mlx_version(&dst)==0 && mlx_string_data(dst)[0]);
    assert(mlx_string_free(dst)==0);
    mlx_vector_string names=mlx_vector_string_new_data((const char*[]){"a","b"},2);
    assert(names.ctx != NULL && mlx_vector_string_free(names)==0);
    mlx_map_string_to_string props=mlx_map_string_to_string_new();
    assert(mlx_map_string_to_string_insert(props,"k","v")==0);
    const char *pv=NULL;
    assert(mlx_map_string_to_string_get(&pv,props,"k")==0 && pv && !strcmp(pv,"v"));
    {
        mlx_map_string_to_array st_arr=mlx_map_string_to_array_new();
        mlx_array st_val=mlx_array_new_float32(3.5f);
        assert(mlx_map_string_to_array_insert(st_arr,"w",st_val)==0);
        char path[128];
        int pn=snprintf(path,sizeof(path),"/tmp/qs_abi_st_%p.safetensors",(void *)&st_arr);
        assert(pn>0 && (size_t)pn<sizeof(path));
        assert(mlx_save_safetensors(path,st_arr,props)==0);
        assert(remove(path)==0);
        assert(mlx_map_string_to_array_free(st_arr)==0);
        assert(mlx_array_free(st_val)==0);
    }
    {
        // Map iterators: 0 for each entry (every key once, in any order), then 2 at the end and after it.
        assert(mlx_map_string_to_string_insert(props,"k2","v2")==0);
        mlx_map_string_to_string_iterator si=mlx_map_string_to_string_iterator_new(props);
        const char *ik=NULL,*iv=NULL;
        int seen=0,count=0,rc;
        while((rc=mlx_map_string_to_string_iterator_next(&ik,&iv,si))==0){
            int bit=!strcmp(ik,"k") && !strcmp(iv,"v") ? 1 : !strcmp(ik,"k2") && !strcmp(iv,"v2") ? 2 : 4;
            assert(bit!=4 && !(seen&bit));
            seen|=bit;
            ++count;
        }
        assert(rc==2 && seen==3 && count==2 && mlx_map_string_to_string_iterator_next(&ik,&iv,si)==2);
        assert(mlx_map_string_to_string_iterator_free(si)==0);

        mlx_map_string_to_array am=mlx_map_string_to_array_new();
        mlx_array one=mlx_array_new_float32(1.f),two=mlx_array_new_float32(2.f),got=mlx_array_new();
        assert(mlx_map_string_to_array_insert(am,"x",one)==0 && mlx_map_string_to_array_insert(am,"y",two)==0);
        mlx_map_string_to_array_iterator ai=mlx_map_string_to_array_iterator_new(am);
        const char *ak=NULL;
        seen=0;
        count=0;
        while((rc=mlx_map_string_to_array_iterator_next(&ak,&got,ai))==0){
            float v=mlx_array_data_float32(got)[0];
            int bit=!strcmp(ak,"x") && v==1.f ? 1 : !strcmp(ak,"y") && v==2.f ? 2 : 4;
            assert(bit!=4 && !(seen&bit));
            seen|=bit;
            ++count;
        }
        assert(rc==2 && seen==3 && count==2 && mlx_map_string_to_array_iterator_next(&ak,&got,ai)==2);
        assert(mlx_map_string_to_array_iterator_free(ai)==0);
        assert(mlx_map_string_to_array_free(am)==0);
        assert(mlx_array_free(one)==0 && mlx_array_free(two)==0 && mlx_array_free(got)==0);
    }
    assert(mlx_map_string_to_string_free(props)==0);
}

static void released(void *payload) {
    ++*(int *)payload;
}

static void value_checks(void) {
    scalar_and_container_checks();
    mlx_vector_string empty=mlx_vector_string_new();
    assert(empty.ctx && mlx_vector_string_free(empty)==0);
    int destroyed=0;
    mlx_array raw=mlx_array_new_data_managed(&destroyed,(int[]){1},1,MLX_INT32,released);
    assert(raw.ctx && destroyed==0 && mlx_array_free(raw)==0 && destroyed==1);
    int calls = 0;
    float data[] = {2.5f, 8.f};
    int shape[] = {2};
    mlx_array a = mlx_array_new_data_managed_payload(
        data, shape, 1, MLX_FLOAT32, &calls, released);
    assert(a.ctx && mlx_array_size(a) == 2 && mlx_array_ndim(a) == 1 && mlx_array_shape(a)[0] == 2);
    assert(mlx_array_nbytes(a) == sizeof data);
    mlx_array b = mlx_array_new();
    assert(mlx_array_set(&b, a) == 0);
    assert(mlx_array_free(a) == 0 && calls == 0);
    assert(mlx_array_data_float32(b)[1] == 8.f);
    assert(mlx_array_free(b) == 0 && calls == 1);

}
